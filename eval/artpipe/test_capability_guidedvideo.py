from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import json
import tempfile

from PIL import Image
import registry
import model_registry
from capabilities.guidedvideo.plan import weights
from capabilities.guidedvideo.run import graph, guides, run, measure


def shot(**extra):
    """A tiny, offline guidedvideo step; guide keys are names, never read from disk."""
    return {"kind": "guidedvideo", "prompt": "wave", "width": 64, "height": 32, "frames": 9, **extra}


def plate(colour):
    """A flat 64x32 guide stand-in."""
    return Image.new("RGB", (64, 32), colour)


def write_plate(root, name, colour):
    path = root / name
    plate(colour).save(path)
    return path


def track(root, frames):
    """A naturally sorted PNG directory, the shape a decoded pose track leaves behind."""
    folder = root / "track"
    folder.mkdir()
    for i, frame in enumerate(frames):
        frame.save(folder / f"{i:04d}.png")
    return folder


def speckle():
    """Deterministic fine noise standing in for a scanned plate."""
    return Image.frombytes("L", (64, 32), bytes(
        (x * 37 + y * 91 + (x * y) % 17) % 256 for y in range(32) for x in range(64))).convert("RGB")


def render_of(dest, frames):
    """Stand in for the executor: writes `frames` as one animated PNG at 24 fps."""
    def render(_graph):
        path = dest / "render.png"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=41)
        return path
    return render


class GuidedTests(unittest.TestCase):
    def test_large_models_guide_both_ends(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key = root / "key.png"
            Image.new("RGB", (64, 32), "red").save(key)
            for engine in ("a14b", "vace14"):
                step = registry.normalize(dict(kind="guidedvideo", engine=engine, first=str(key),
                                               seed=17, prompt="wave", width=64, height=32, frames=9, loop=True))
                registry.validate(step)
                data = graph(step, root, *guides(step, Path))
                nodes = {n["class_type"]: n["inputs"] for n in data.values()}
                self.assertEqual(nodes["VAELoader"]["vae_name"], "wan_2.1_vae.safetensors")
                if engine == "a14b":
                    controls = nodes["WanFirstLastFrameToVideo"]
                    self.assertEqual(controls["start_image"], controls["end_image"])
                    for extra in (dict(track="poses"), dict(denoise=0.8), dict(strength=0.1)):
                        with self.assertRaises(ValueError):
                            registry.validate({**step, **extra})
                else:
                    self.assertIn("control_masks", nodes["WanVaceToVideo"])
                    self.assertIn("14B", nodes["UNETLoader"]["unet_name"])

    def test_vace_conditions_and_trims_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key = root / "key.png"
            Image.new("RGB", (64, 32), "red").save(key)
            step = registry.normalize(dict(kind="guidedvideo", engine="vace", first=str(key),
                                           reference=str(key), seed=17, prompt="wave", strength=0.4,
                                           width=64, height=32, frames=9, loop=True))
            registry.validate(step)
            data = graph(step, root, *guides(step, Path), key)
            nodes = {n["class_type"]: n["inputs"] for n in data.values()}
            self.assertEqual(nodes["WanVaceToVideo"]["strength"], 0.4)
            self.assertIn("reference_image", nodes["WanVaceToVideo"])
            self.assertEqual(nodes["TrimVideoLatent"]["trim_amount"][1], 3)
            self.assertEqual(nodes["KSampler"]["latent_image"][1], 2)
            self.assertEqual(data[nodes["VAEDecode"]["samples"][0]]["class_type"], "TrimVideoLatent")
            selected = {Path(r["path"]).name for r in weights(step, model_registry.load_locks())}
            self.assertEqual(selected, {nodes["UNETLoader"]["unet_name"], nodes["VAELoader"]["vae_name"],
                                        nodes["CLIPLoader"]["clip_name"]})
            self.assertNotIn("SetLatentNoiseMask", nodes)

    def test_temporal_mask_and_loop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "key.png"
            Image.new("RGB", (64, 32), "red").save(source)
            for count, loop, static in [(9, True, True), (13, True, False), (17, False, False)]:
                dest = root / str(count)
                dest.mkdir()
                step = registry.normalize(dict(kind="guidedvideo", width=64, height=32, frames=count,
                                               seed=1, prompt="wave", first=str(source), loop=loop))
                registry.validate(step)

                def render(graph):
                    nodes = {n["class_type"]: n["inputs"] for n in graph.values()}
                    self.assertEqual(nodes["KSampler"]["denoise"], 1.0)
                    def length(edge):
                        node = graph[edge[0]]
                        if node["class_type"] in ("LoadImage", "ImageCrop"):
                            return 1
                        return sum(length(v) for v in node["inputs"].values())
                    self.assertEqual(length(nodes["VAEEncode"]["pixels"]), count)
                    self.assertEqual(length(nodes["ImageToMask"]["image"]), (count-1)//4+1)
                    frames = [Image.new("RGB", (64, 32), "red" if static and i == count-2 else (i, 1, 2))
                              for i in range(count)]
                    path = dest / "test.png"
                    frames[0].save(path, save_all=True, append_images=frames[1:], duration=41)
                    return path

                path = run(step, dest, Path, render)
                self.assertEqual(json.loads(path.read_text())["count"], count - int(loop))
                self.assertEqual(len(list((dest / "frames").glob("*.png"))), count - int(loop))
                self.assertEqual(measure(step, path)["unique_loop_ends"], not static)
                with Image.open(dest / "frames/0000.png") as image:
                    self.assertEqual(image.getpixel((12, 12)), (255, 0, 0, 255))

    def test_a_break_before_the_last_picture_is_a_warning(self):
        from capabilities.guidedvideo.run import warnings

        with tempfile.TemporaryDirectory() as folder:
            for name, level in (("steady", lambda i: 9 * i), ("break", lambda i: i + 60 * (i > 5))):
                root = Path(folder) / name
                root.mkdir()
                frames = [Image.new("RGB", (64, 32), (level(i),) * 3) for i in range(9)]
                frames[0].save(root / "first.png")
                frames[-1].save(root / "last.png")
                step = registry.normalize(dict(kind="guidedvideo", width=64, height=32, frames=9, seed=1, prompt="go",
                                               first=str(root / "first.png"), last=str(root / "last.png")))

                def render(graph):
                    path = root / "film.png"
                    frames[0].save(path, save_all=True, append_images=frames[1:], duration=41)
                    return path
                run(step, root, Path, render)
                self.assertEqual([w.split(". ")[0] for w in warnings(step, root)],
                                 ["The film jumps at frame 6"] if name == "break" else [])

    def test_needs_groups_and_nodes_follow_the_engine(self):
        for engine, group, nodes in (
                ("ti2v", "comfy/wan", ("VAEEncode", "SetLatentNoiseMask")),
                ("vace", "comfy/vace", ("WanVaceToVideo", "TrimVideoLatent")),
                ("vace14", "comfy/vace", ("WanVaceToVideo", "TrimVideoLatent")),
                ("a14b", "comfy/a14b", ("KSamplerAdvanced", "WanFirstLastFrameToVideo"))):
            declared = registry.needs(shot(engine=engine))
            self.assertEqual(declared["group"], group, engine)
            self.assertEqual(declared["packages"], ["PIL"], engine)
            for node in nodes:
                self.assertIn(node, declared["nodes"], engine)

    def test_grain_patches_declare_the_spatial_packages(self):
        declared = registry.needs(shot(grain_patches=[[0, 0, 32, 32]]))
        self.assertEqual(declared["packages"], ["PIL", "numpy", "cv2"])

    def test_grain_report_is_an_undelivered_companion(self):
        declared = registry.outputs(shot(grain_patches=[[0, 0, 32, 32]]))
        self.assertEqual(declared["grain.json"]["type"], "json")
        self.assertIs(declared["grain.json"]["deliver"], False)
        self.assertNotIn("grain.json", registry.outputs(shot()))

    def test_condition_notes_are_keyed_by_capability_fields(self):
        spec = registry.PLUGINS["guidedvideo"]
        notes = registry.detail(spec)["conditions"]
        self.assertTrue(notes)
        self.assertTrue(set(notes) <= set(registry.fields(spec)), set(notes))

    def test_wan_size_and_frame_rules_reach_the_step(self):
        for bad in (dict(frames=10), dict(width=33)):
            with self.assertRaises(ValueError):
                registry.validate(shot(first="first.png", **bad))

    def test_a_plain_call_starts_from_full_noise_at_the_trained_size(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key = write_plate(root, "key.png", "red")
            poses = track(root, [plate("blue")] * 33)
            for extra, size, noise in [
                    (dict(first="key"), (1280, 704), 1.0), (dict(first="key", last="key"), (1280, 704), 1.0),
                    (dict(first="key", size="small"), (832, 480), 1.0), (dict(first="key", width=64, height=32), (64, 32), 1.0),
                    (dict(first="key", denoise=0.6), (1280, 704), 0.6),
                    # A track or reference reaches the model only through what the noise leaves of it.
                    (dict(track="track"), (1280, 704), 0.8), (dict(reference="key"), (1280, 704), 0.8),
                    (dict(first="key", engine="vace"), (832, 480), 1.0), (dict(first="key", engine="a14b", size="small"), (640, 352), None)]:
                with self.subTest(extra=extra):
                    step = registry.normalize({"kind": "guidedvideo", "prompt": "wave", "seed": 1, **extra})
                    registry.validate(step)
                    dest = Path(tempfile.mkdtemp(dir=root))
                    seen = {}

                    def render(data):
                        nodes = {n["class_type"]: n["inputs"] for n in data.values()}
                        seen["denoise"] = nodes.get("KSampler", {}).get("denoise")
                        path = dest / "render.png"
                        frames = [Image.new("RGB", size, (i, 1, 2)) for i in range(33)]
                        frames[0].save(path, save_all=True, append_images=frames[1:], duration=41, compress_level=1)
                        return path

                    run(step, dest, lambda name: poses if name == "track" else key, render)
                    self.assertEqual(seen["denoise"], noise)
                    with Image.open(dest / "frames/0001.png") as frame:
                        self.assertEqual(frame.size, size)
                    self.assertEqual(len(list((dest / "frames").glob("*.png"))), 33)
            with self.assertRaisesRegex(ValueError, "width and height together"):
                registry.validate({"kind": "guidedvideo", "prompt": "wave", "first": "key", "width": 64})

    def test_vace_takes_strength_and_ti2v_takes_denoise(self):
        for engine in ("vace", "vace14"):
            with self.assertRaises(ValueError):
                registry.validate(shot(first="first.png", engine=engine, denoise=0.5))
        with self.assertRaises(ValueError):
            registry.validate(shot(first="first.png", engine="ti2v", strength=0.4))
        registry.validate(shot(first="first.png", engine="ti2v", denoise=0.5))
        registry.validate(shot(first="first.png", engine="vace", strength=0.4))

    def test_a14b_takes_one_opening_image(self):
        with self.assertRaises(ValueError):
            registry.validate(shot(engine="a14b", first="first.png", reference="ref.png"))
        registry.validate(shot(engine="a14b", first="first.png"))
        registry.validate(shot(engine="a14b", reference="ref.png"))

    def test_any_single_guide_is_enough(self):
        for guide in ({"first": "first.png"}, {"last": "last.png"},
                      {"reference": "ref.png"}, {"track": "poses"}):
            registry.validate(shot(**guide))
        with self.assertRaises(ValueError):
            registry.validate(shot(mask="mask.png"))

    def test_reference_and_track_do_not_combine(self):
        with self.assertRaises(ValueError):
            registry.validate(shot(reference="ref.png", track="poses"))
        registry.validate(shot(reference="ref.png"))
        registry.validate(shot(track="poses"))

    def test_loop_rejects_a_closing_key(self):
        step = shot(first="first.png", last="last.png", loop=True)
        with self.assertRaises(ValueError):
            registry.validate(step)
        step.pop("last")
        registry.validate(step)

    def test_two_locked_frames_need_motion_room(self):
        step = shot(first="first.png", last="last.png", frames=5)
        with self.assertRaises(ValueError):
            registry.validate(step)
        registry.validate({**step, "frames": 9})

    def test_a_track_supplies_every_guide_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            colours = [(i * 25, 7, 200) for i in range(9)]
            step = registry.normalize(shot(track=str(track(root, [plate(c) for c in colours])), seed=3))
            registry.validate(step)
            frames, masks = guides(step, Path)
            self.assertEqual([frame.getpixel((3, 3)) for frame in frames], colours)
            self.assertEqual([mask.getextrema() for mask in masks], [(255, 255)] * 9)

    def test_a_track_of_the_wrong_length_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            step = registry.normalize(shot(track=str(track(root, [plate((9, 9, 9))] * 5)), seed=3))
            registry.validate(step)
            with self.assertRaises(ValueError):
                guides(step, Path)

    def test_an_opening_key_replaces_the_tracks_first_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            colours = [(i * 25, 7, 200) for i in range(9)]
            step = registry.normalize(shot(first=str(write_plate(root, "key.png", "magenta")), seed=3,
                                           track=str(track(root, [plate(c) for c in colours]))))
            registry.validate(step)
            frames, masks = guides(step, Path)
            self.assertEqual(frames[0].getpixel((3, 3)), (255, 0, 255))
            self.assertEqual(frames[1].getpixel((3, 3)), colours[1])
            self.assertEqual(masks[0].getextrema(), (0, 0))

    def test_a_loop_closes_the_track_with_its_opening_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            colours = [(i * 25, 7, 200) for i in range(9)]
            step = registry.normalize(shot(track=str(track(root, [plate(c) for c in colours])), seed=3,
                                           loop=True))
            registry.validate(step)
            frames, masks = guides(step, Path)
            self.assertEqual(frames[0].getpixel((3, 3)), colours[0])
            self.assertEqual(frames[1].getpixel((3, 3)), colours[1])
            self.assertEqual(frames[-1].getpixel((3, 3)), colours[0])
            self.assertEqual(masks[0].getextrema(), (0, 0))
            self.assertEqual(masks[-1].getextrema(), (0, 0))

    def test_a_closing_key_locks_only_the_last_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            step = registry.normalize(shot(last=str(write_plate(root, "key.png", "blue")), seed=3))
            registry.validate(step)
            frames, masks = guides(step, Path)
            self.assertEqual([frame.getpixel((3, 3)) for frame in frames], [(0, 0, 255)] * 9)
            self.assertEqual([mask.getextrema() for mask in masks], [(255, 255)] * 8 + [(0, 0)])

    def test_first_and_last_ramp_linearly_between_the_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            step = registry.normalize(shot(first=str(write_plate(root, "a.png", "black")), seed=3,
                                           last=str(write_plate(root, "b.png", "white"))))
            registry.validate(step)
            frames, _ = guides(step, Path)
            for i, frame in enumerate(frames):
                self.assertAlmostEqual(frame.getpixel((3, 3))[0], 255 * i / 8, delta=1)

    def test_a_reference_alone_repeats_across_every_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            step = registry.normalize(shot(reference=str(write_plate(root, "ref.png", "green")), seed=3))
            registry.validate(step)
            frames, masks = guides(step, Path)
            self.assertEqual([frame.getpixel((3, 3)) for frame in frames], [(0, 128, 0)] * 9)
            self.assertEqual([mask.getextrema() for mask in masks], [(255, 255)] * 9)

    def test_a_mask_selects_where_motion_is_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            region = plate((0, 0, 0))
            region.paste((255, 0, 0), (32, 0, 64, 32))
            region.save(root / "mask.png")
            with self.assertRaisesRegex(ValueError, "videofill"):
                registry.validate(registry.normalize(shot(first=str(write_plate(root, "key.png", "green")),
                                                          seed=3, mask=str(root / "mask.png"))))
            step = registry.normalize(shot(engine="vace", first=str(write_plate(root, "key.png", "green")),
                                           seed=3, mask=str(root / "mask.png")))
            registry.validate(step)
            _, masks = guides(step, Path)
            self.assertEqual(masks[1].mode, "L")
            self.assertEqual(masks[1].getpixel((3, 3)), 0)
            self.assertEqual(masks[1].getpixel((60, 3)), 76)

    def test_a_mask_with_no_motion_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("L", (64, 32), 0).save(root / "mask.png")
            step = registry.normalize(shot(engine="vace", first=str(write_plate(root, "key.png", "green")),
                                           seed=3, mask=str(root / "mask.png")))
            registry.validate(step)
            with self.assertRaises(ValueError):
                guides(step, Path)

    def test_the_control_video_is_bundled_into_image_batches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            step = registry.normalize(shot(engine="vace", seed=17, loop=True,
                                           first=str(write_plate(root, "key.png", "red"))))
            registry.validate(step)
            data = graph(step, root, *guides(step, Path))
            nodes = {n["class_type"]: n["inputs"] for n in data.values()}
            self.assertEqual(data[nodes["WanVaceToVideo"]["control_video"][0]]["class_type"], "ImageBatch")

    def test_mask_nodes_are_keyed_on_the_red_channel(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key = write_plate(root, "key.png", "red")
            for engine, owner, slot in (("vace", "WanVaceToVideo", "control_masks"),
                                        ("ti2v", "SetLatentNoiseMask", "mask")):
                step = registry.normalize(shot(engine=engine, seed=17, loop=True, first=str(key)))
                registry.validate(step)
                data = graph(step, root, *guides(step, Path))
                nodes = {n["class_type"]: n["inputs"] for n in data.values()}
                node = data[nodes[owner][slot][0]]
                self.assertEqual(node["class_type"], "ImageToMask", engine)
                self.assertEqual(node["inputs"]["channel"], "red", engine)

    def test_every_image_the_graph_loads_is_written_beside_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            step = registry.normalize(shot(engine="vace", seed=17, loop=True,
                                           first=str(write_plate(root, "key.png", "red"))))
            registry.validate(step)
            data = graph(step, root, *guides(step, Path))
            loaded = [n["inputs"]["image"] for n in data.values() if n["class_type"] == "LoadImage"]
            self.assertTrue(loaded)
            for path in loaded:
                self.assertTrue(Path(path).is_file(), path)

    def test_the_a14b_start_image_needs_first_or_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key = write_plate(root, "key.png", "blue")
            for fields, expected in ((dict(reference=str(key)), True), (dict(last=str(key)), False)):
                step = registry.normalize(shot(engine="a14b", seed=17, **fields))
                registry.validate(step)
                data = graph(step, root, *guides(step, Path))
                nodes = {n["class_type"]: n["inputs"] for n in data.values()}
                self.assertIn("WanFirstLastFrameToVideo", nodes, fields)
                self.assertEqual("start_image" in nodes["WanFirstLastFrameToVideo"], expected, fields)

    def test_the_a14b_end_image_needs_a_closing_key_or_a_loop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            step = registry.normalize(shot(engine="a14b", seed=17,
                                           first=str(write_plate(root, "key.png", "blue"))))
            registry.validate(step)
            data = graph(step, root, *guides(step, Path))
            nodes = {n["class_type"]: n["inputs"] for n in data.values()}
            self.assertIn("start_image", nodes["WanFirstLastFrameToVideo"])
            self.assertNotIn("end_image", nodes["WanFirstLastFrameToVideo"])

    def test_the_reference_travels_from_run_into_the_graph(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root / "run"
            dest.mkdir()
            key = write_plate(root, "key.png", "red")
            step = registry.normalize(shot(engine="vace", seed=17, strength=0.4, first=str(key),
                                           reference=str(key)))
            registry.validate(step)
            seen = []

            def render(data):
                seen.append(data)
                frames = [plate((i, 1, 2)) for i in range(9)]
                path = dest / "render.png"
                frames[0].save(path, save_all=True, append_images=frames[1:], duration=41)
                return path

            run(step, dest, Path, render)
            nodes = {n["class_type"]: n["inputs"] for n in seen[0].values()}
            self.assertIn("reference_image", nodes["WanVaceToVideo"])

    def test_the_grain_profile_comes_from_the_opening_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root / "run"
            dest.mkdir()
            step = registry.normalize(shot(seed=43, grain_patches=[[0, 0, 64, 32]],
                                           track=str(track(root, [speckle()] + [plate((137, 137, 137))] * 8))))
            registry.validate(step)
            run(step, dest, Path, render_of(dest, [plate((137 + i, 137, 137)) for i in range(9)]))
            report = json.loads((dest / "grain.json").read_text())
            self.assertGreater(report["frames"][0]["added_rms"], 1)

    def test_the_wrap_report_records_the_loop_gap_and_interior_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root / "run"
            dest.mkdir()
            step = registry.normalize(shot(first=str(write_plate(root, "key.png", "black")), seed=3))
            registry.validate(step)
            rendered = [plate((0, 0, 0) if i % 2 == 0 else (255, 255, 255)) for i in range(9)]
            run(step, dest, Path, render_of(dest, rendered))
            text = (dest / "wrap.json").read_text()
            self.assertTrue(text.endswith("\n"))
            self.assertEqual(json.loads(text), {"loop": False, "dropped_closing_key": False,
                                                "duplicate_ends": True, "wrap_mae": 0.0,
                                                "interior_mae": 255.0})

    def test_the_delivered_sheet_records_centre_registration_and_plain_blend(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root / "run"
            dest.mkdir()
            step = registry.normalize(shot(first=str(write_plate(root, "key.png", "red")), seed=3))
            registry.validate(step)
            path = run(step, dest, Path, render_of(dest, [plate((i, 1, 2)) for i in range(9)]))
            data = json.loads(path.read_text())
            self.assertEqual(data["anchor"], [32, 16])
            self.assertEqual(data["anchor_mode"], "center")
            self.assertEqual(data["blend"], "normal")
