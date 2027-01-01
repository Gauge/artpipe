"""File declarations for real CPU worker calls in a disposable directory.

The matrix exercises named modes only. It does not exercise the renderer,
queues, model-backed variants of covered kinds, or every option combination.
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry


HOST_DEPENDENT = set("""
accessibility adaptive audiopack audiorepair branching clothbake colordeliver glbcheck glbmaps
glbpack haircards ktx2 modular scene3d spatialsound vat vectorise vid2sheet videocut videoexport videofoley
check3d complete3d joints3d partedit printprep scenepeel separate3d verify3d
""".split())

# These workbench paths require the closed renderer, a native builder or photo intake.
OUTSIDE_WALK = set("""
audio audio2midi audioupscale background basemesh billboardfx build3d camfit cardrig cast character
charfit charlook charpaint charrig collision comfygraph delivery3d depth dialoguebank diorama dirsprite
dress_stack dresslook environment faceanim finish3d foliage fontatlas fracture garmentextract greybody
guidedvideo icon illustration image img2img impostor inpaint interpolate isolate keypoints
lathe layerfind layerise light_split lipsync litscene lod lookreview loraprep loratrain machine
machine_read maskparts materialset mesh meshdetail meshfix meshimport meshprep meshsplit mocap
motionlayer multiview music objectfit objectviews openends outpaint parallax partsplit photoscan photosheet
pixelanim pixelicon portrait portraitset pose prop provider refset refsheet region_variant
repaint repair retarget retexture rig segment sfx sfx_moss shadowproxy skybox soundpick splatgen
symbolic textmotion texture tile3d trace transcriptalign turn3d undress vfx3d video videodepth
videofill videoupscale voice voicefill voxstack wardrobe
""".split())

ADDRESSABLE = {
    "animqa": {"loop-preview-800.png"},
    "normalmap": {"repeat-check.png"},
    **{kind: {f"{kind}.json"} for kind in ("dircheck", "glbcheck", "wavcheck", "qacheck")},
    "layers": {"layout.json"},
    "cutoutrig": {"composite.png", "layout.json"},
    "inkpaint": {"layout.json"},
    "layerexport": {"masks"},
}


def workbench_cases(folder):
    import hashlib
    import numpy as np
    from eval.artpipe.test_workbench_part_edit import q
    from eval.artpipe.test_workbench_scene_peel import OBJECTS, VIEWS, fixture
    from workbench import separate

    model = folder / "assembly.glb"
    q.write(model, {"body": q.block((12, 12, 4), (0, 0, 2)),
                    "cover": q.block((6, 6, 1), (0, 0, 4.5))})
    scene, _ = fixture(folder, welded=False)
    cameras = folder / "cameras.json"
    cameras.write_text(json.dumps(VIEWS))

    whole = folder / "whole.glb"
    q.write(whole, {"whole": q.block((10, 10, 6), (0, 0, 3))})
    proposal = folder / "proposal"
    proposal.mkdir()
    order_file = proposal / "order.json"
    order_file.write_text(json.dumps({"model": str(whole), "parts": ["body", "cap"]}))
    selected = separate.read_order(order_file)
    (proposal / "proposal.json").write_text(json.dumps({
        "model_sha256": hashlib.sha256(whole.read_bytes()).hexdigest(), "names": list(selected["parts"]),
        "selection": separate.selection(selected), "questions": [], "not_found": [],
    }))
    owners = np.array([1] * 2 + [0] * 10)
    np.savez_compressed(proposal / "proposal.npz", label=owners, unsure=np.zeros(12, dtype=bool),
                        patch=owners, hidden=np.zeros(12, dtype=bool))

    return [
        ("check3d_contact", {"kind": "check3d", "mode": "contact", "model": str(model)}),
        ("complete3d_propose", {"kind": "complete3d", "model": str(model), "without": ["cover"]}),
        ("joints3d_join", {"kind": "joints3d", "model": str(model), "parts": ["body", "cover"], "name": "assembly"}),
        ("partedit_remove", {"kind": "partedit", "model": str(model), "part": "cover"}),
        ("printprep_check", {"kind": "printprep", "model": str(model), "wall_mm": 0.5}),
        ("scenepeel_named", {"kind": "scenepeel", "model": str(scene), "objects": OBJECTS, "cameras": str(cameras)}),
        ("separate3d_cut", {"kind": "separate3d", "mode": "cut", "proposal": str(proposal)}),
        ("verify3d_same", {"kind": "verify3d", "before": str(model), "after": str(model), "parts": ["body", "cover"]}),
    ]


class WrittenFilesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_real_cpu_runs_only_leave_declared_files_behind(self):
        """Run CPU-runnable legacy and capability kinds on small synthetic inputs and inspect every file left in dest."""
        import importlib
        import math
        import os
        import struct
        import wave

        import numpy as np
        from PIL import Image, ImageDraw
        import contract
        import main as art_main
        import vectorise
        from paths import find_command, runtime_path

        td = self.root / "cpu_walk"
        td.mkdir()

        def make_wav(path, seconds=0.4, sr=22050, freq=440.0):
            n = int(sr * seconds)
            t = np.arange(n, dtype=np.float32) / sr
            sig = 0.3 * np.sin(2 * math.pi * freq * t)
            env = np.minimum(1.0, np.minimum(t / 0.04, (seconds - t) / 0.04))
            pcm = (np.clip(sig * env, -1.0, 1.0) * 32767.0).astype("<i2")
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(sr)
                handle.writeframes(pcm.tobytes())
            return path

        def make_sprite(size=(64, 64), offset=(0, 0), color=(200, 90, 60, 255)):
            img = Image.new("RGBA", size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)
            w, h = size
            ox, oy = offset
            draw.ellipse((w // 6 + ox, h // 6 + oy, w * 5 // 6 + ox, h * 5 // 6 + oy),
                         fill=color, outline=(25, 20, 20, 255), width=max(1, w // 32))
            draw.rectangle((w // 3 + ox, h // 3 + oy, w * 2 // 3 + ox, h * 2 // 3 + oy), fill=(240, 220, 180, 255))
            return img

        def make_photo(size=(64, 64)):
            w, h = size
            y, x = np.mgrid[0:h, 0:w]
            r = np.clip(90 + 100 * np.sin(x * 0.15) * np.cos(y * 0.12) + x * 0.8, 0, 255).astype(np.uint8)
            g = np.clip(110 + 70 * np.cos((x + y) * 0.1) + y * 0.6, 0, 255).astype(np.uint8)
            b = np.clip(130 + 60 * np.sin((x - y) * 0.13), 0, 255).astype(np.uint8)
            return Image.fromarray(np.stack([r, g, b], axis=-1), "RGB")

        # Small synthetic fixtures.
        rgb = td / "photo.png"
        make_photo((64, 64)).save(rgb)
        rgb2 = td / "photo2.png"
        make_photo((64, 64)).transpose(Image.FLIP_LEFT_RIGHT).save(rgb2)
        rgba = td / "sprite.png"
        make_sprite((64, 64)).save(rgba)
        rgba2 = td / "sprite2.png"
        make_sprite((64, 64), offset=(2, 0), color=(70, 150, 210, 255)).save(rgba2)
        mask = td / "mask.png"
        mask_im = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(mask_im).ellipse((12, 12, 52, 52), fill=255)
        mask_im.save(mask)
        trimap = td / "trimap.png"
        tri_im = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(tri_im).ellipse((10, 10, 54, 54), fill=128)
        ImageDraw.Draw(tri_im).ellipse((16, 16, 48, 48), fill=255)
        tri_im.save(trimap)
        depth = td / "depth.png"
        y_grid = np.mgrid[0:64, 0:64][0]
        Image.fromarray(np.clip(40 + y_grid * 3, 0, 255).astype(np.uint8), "L").save(depth)
        normal = td / "normal.png"
        Image.new("RGB", (64, 64), (128, 128, 255)).save(normal)

        tiny_strip = td / "tiny_strip.png"
        tstrip = Image.new("RGBA", (64, 16), (0, 0, 0, 0))
        for i in range(4):
            tstrip.paste(make_sprite((16, 16), offset=(i % 2, 0), color=(200, 80 + i * 20, 50, 255)), (i * 16, 0))
        tstrip.save(tiny_strip)

        big_strip = td / "big_strip.png"
        bstrip = Image.new("RGBA", (256, 64), (0, 0, 0, 0))
        for i in range(4):
            bstrip.paste(make_sprite((64, 64), offset=(i * 2 - 2, 0), color=(180, 90 + i * 15, 60, 255)), (i * 64, 0))
        bstrip.save(big_strip)

        frames_dir = td / "frames"
        frames_dir.mkdir()
        for i in range(4):
            make_sprite((64, 64), offset=(i * 2 - 2, 0), color=(180, 90 + i * 15, 60, 255)).save(frames_dir / f"{i:04d}.png")

        atlas_png = td / "atlas.png"
        bstrip.save(atlas_png)
        atlas_json = td / "atlas.json"
        atlas_json.write_text(json.dumps({
            "meta": {"image": "atlas.png", "size": {"w": 256, "h": 64}, "fps": 8, "loop": True,
                     "pages": [{"image": "atlas.png", "size": {"w": 256, "h": 64}}]},
            "frames": [
                {"filename": f"f{i:04d}.png", "frame": {"x": i * 64, "y": 0, "w": 64, "h": 64},
                 "sourceSize": {"w": 64, "h": 64}, "spriteSourceSize": {"x": 0, "y": 0, "w": 64, "h": 64},
                 "pivot": {"x": 0.5, "y": 0.5}, "rotated": False, "trimmed": False, "duration": 125, "page": 0}
                for i in range(4)
            ],
        }), encoding="utf-8")

        wav = make_wav(td / "sound.wav", seconds=0.4, freq=440.0)
        wav2 = make_wav(td / "sound2.wav", seconds=0.4, freq=330.0)
        cues_list = td / "cues.json"
        cues_list.write_text(json.dumps([
            {"start": 0.0, "end": 0.2, "text": "Hello world"},
            {"start": 0.2, "end": 0.4, "text": "Testing line"},
        ]), encoding="utf-8")

        ply_bin = td / "cloud.ply"
        ply_header = (
            "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
            "property float opacity\n"
            "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
            "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
            "end_header\n"
        ).encode("ascii")
        ply_pts = [
            (0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 2.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0),
            (0.4, 0.0, 0.0, 0.5, 0.1, 0.1, 2.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0),
            (0.0, 0.4, 0.0, 0.1, 0.5, 0.1, 2.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.4, 0.1, 0.1, 0.5, 2.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0),
        ]
        ply_bin.write_bytes(ply_header + b"".join(struct.pack("<14f", *pt) for pt in ply_pts))

        def resolve(value):
            p = Path(value)
            return p if p.is_absolute() else (td / p)

        def no_render(graph):
            raise AssertionError("GPU/ComfyUI render must not run in CPU file walk")

        # Produce real intermediate artifacts via CPU steps (elements -> layerset, layers -> ora, sockettrack -> animmeta).
        edge_dest = td / "prep_edge"
        edge_dest.mkdir()
        registry.run_module("layeredge").run(
            registry.normalize({"id": "e", "kind": "layeredge", "seed": 17,
                                "input": str(rgb), "mask": str(mask), "engine": "hard"}),
            edge_dest, resolve, no_render,
        )
        real_elements = edge_dest / "elements.json"

        order_dest = td / "prep_order"
        order_dest.mkdir()
        registry.run_module("layerorder").run(
            registry.normalize({"id": "o", "kind": "layerorder", "seed": 17,
                                "input": str(rgb), "elements": str(real_elements)}),
            order_dest, resolve, no_render,
        )
        real_layerset = order_dest / "layerset.json"
        ls_names = [row["name"] for row in json.loads(real_layerset.read_text(encoding="utf-8")).get("layers", [])]

        ora_dest = td / "prep_ora"
        ora_dest.mkdir()
        import sprites
        sprites.sprites({"id": "l", "kind": "layers", "seed": 17,
                         "layers": [{"name": "bg", "input": str(rgb)}, {"name": "fg", "input": str(rgba)}]},
                        ora_dest, resolve, no_render)
        real_ora = ora_dest / "layers.ora"

        st_dest = td / "prep_socket"
        st_dest.mkdir()
        registry.run_module("sockettrack").run(
            registry.normalize({"id": "st", "kind": "sockettrack", "seed": 17, "input": str(atlas_json),
                                "anchors": {"hand": [{"frame": 0, "x": 0.5, "y": 0.5}],
                                            "grip": [{"frame": 0, "x": 0.5, "y": 0.5}]}}),
            st_dest, resolve, no_render,
        )
        real_sockets = st_dest / "animmeta.json"

        # Optional fixtures when trimesh / ffmpeg are installed.
        glb = None
        try:
            import trimesh
            mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
            mesh.visual = trimesh.visual.TextureVisuals(
                uv=np.zeros((len(mesh.vertices), 2), dtype=np.float32),
                image=make_photo((32, 32)),
            )
            glb = td / "box.glb"
            mesh.export(str(glb), file_type="glb")
        except Exception:
            glb = None

        mp4_audio = mp4_silent = None
        ffmpeg = find_command("ffmpeg")
        if ffmpeg and find_command("ffprobe"):
            vdir = td / "vframes"
            vdir.mkdir()
            for i in range(6):
                im = make_photo((64, 64))
                ImageDraw.Draw(im).rectangle((4 + i * 6, 16, 16 + i * 6, 48), fill=(240, 200, 60))
                im.save(vdir / f"{i:04d}.png")
            for target, audio_path in ((td / "clip_audio.mp4", wav), (td / "clip_silent.mp4", None)):
                for vcodec in ("libx264", "mpeg4"):
                    cmd = [str(ffmpeg), "-y", "-framerate", "8", "-i", str(vdir / "%04d.png")]
                    if audio_path:
                        cmd += ["-i", str(audio_path), "-c:a", "aac", "-shortest"]
                    cmd += ["-c:v", vcodec, "-pix_fmt", "yuv420p", str(target)]
                    if subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                        break
            if (td / "clip_audio.mp4").is_file() and (td / "clip_silent.mp4").is_file():
                mp4_audio, mp4_silent = td / "clip_audio.mp4", td / "clip_silent.mp4"

        cases = [
            # Legacy CPU kinds
            ("animqa_tiny_loop", {"kind": "animqa", "input": str(tiny_strip), "columns": 4, "loop": True}),
            ("animqa_tiny_noloop", {"kind": "animqa", "input": str(tiny_strip), "columns": 4, "loop": False}),
            ("animqa_big_loop", {"kind": "animqa", "input": str(big_strip), "columns": 4, "loop": True}),
            ("animexport", {"kind": "animexport", "input": str(atlas_json)}),
            ("animexport_tp", {"kind": "animexport", "input": str(atlas_json), "texturepacker": "hash"}),
            ("animate", {"kind": "animate", "parts": [{"name": "body", "input": str(rgba), "pivot": [32, 32]}], "count": 4, "size": [64, 64]}),
            ("atlas", {"kind": "atlas", "input": str(frames_dir), "columns": 4}),
            ("atlaspack", {"kind": "atlaspack", "frames": [str(rgba), str(rgba2)]}),
            ("atlaspack_noprev", {"kind": "atlaspack", "frames": [str(rgba), str(rgba2)], "preview": False}),
            ("audioloop", {"kind": "audioloop", "input": str(wav)}),
            ("audioloop_split", {"kind": "audioloop", "input": str(wav), "split": True}),
            ("audioqa", {"kind": "audioqa", "input": str(wav)}),
            ("audioqa_spec", {"kind": "audioqa", "input": str(wav), "spectrogram": True}),
            ("autotile", {"kind": "autotile", "input": str(rgb), "transition": str(rgb2)}),
            ("autotile_noprev", {"kind": "autotile", "input": str(rgb), "transition": str(rgb2), "preview": False}),
            ("dircheck", {"kind": "dircheck", "input": str(atlas_json)}),
            ("edit_recolor", {"kind": "edit", "input": str(rgba), "recolor": [{"name": "body", "mask": str(mask), "color": "#3c80c8"}]}),
            ("edit_canvas", {"kind": "edit", "input": str(rgba), "canvas": {"size": [96, 96]}}),
            ("flipbook", {"kind": "flipbook", "input": str(atlas_json)}),
            ("layers_pack", {"kind": "layers", "layers": [{"name": "bg", "input": str(rgb)}, {"name": "fg", "input": str(rgba)}]}),
            ("layers_unpack", {"kind": "layers", "input": str(real_ora)}),
            ("litsprite_bevel", {"kind": "litsprite", "input": str(rgba), "method": "bevel"}),
            ("litsprite_seq", {"kind": "litsprite", "input": str(frames_dir), "method": "bevel"}),
            ("litsprite_photo", {"kind": "litsprite", "input": [str(rgba), str(rgba), str(rgba)], "method": "photometric", "lights": [[1, 0, 1], [-1, 0, 1], [0, 1, 1]]}),
            ("looklock", {"kind": "looklock", "name": "testlook", "model": "sdxl", "references": ["photo.png"]}),
            ("normalmap_tile", {"kind": "normalmap", "input": str(rgb)}),
            ("normalmap_notile", {"kind": "normalmap", "input": str(rgb), "tileable": False}),
            ("normalmap_noprev", {"kind": "normalmap", "input": str(rgb), "preview": False}),
            ("particles", {"kind": "particles", "preset": "embers", "count": 4, "size": [32, 32]}),
            ("pixelize_1x", {"kind": "pixelize", "input": str(rgba), "colors": 8, "size": 32, "upscale": 1}),
            ("pixelize_2x", {"kind": "pixelize", "input": str(rgba), "colors": 8, "size": 32, "upscale": 2}),
            ("pixelize_idx", {"kind": "pixelize", "input": str(rgba), "colors": 8, "size": 32, "indexed": {}}),
            ("qacheck", {"kind": "qacheck", "media": "image", "takes": {"a": str(rgba)}}),
            ("sfxvar", {"kind": "sfxvar", "input": str(wav), "count": 2}),
            ("subtitles", {"kind": "subtitles", "input": str(cues_list), "format": "vtt"}),
            ("tile", {"kind": "tile", "input": str(rgb)}),
            ("uisound", {"kind": "uisound", "cues": ["click", "hover"]}),
            ("upscale_lanczos", {"kind": "upscale", "input": str(rgb), "scale": 2, "method": "lanczos"}),
            ("wavcheck", {"kind": "wavcheck", "input": str(wav)}),
            # CPU capabilities
            ("airnoise", {"kind": "airnoise", "sound": "wind", "seconds": 4}),
            ("ambience", {"kind": "ambience", "samples": [str(wav)], "seconds": 1.0, "layers": [{"clips": [0], "pan": 0.0, "envelope": [[0, 1], [1, 1]]}]}),
            ("animmeta", {"kind": "animmeta", "input": str(atlas_json)}),
            ("atlasmips", {"kind": "atlasmips", "input": str(atlas_json)}),
            ("compose", {"kind": "compose", "layers": [{"image": str(rgb)}, {"image": str(rgba), "z": 1}]}),
            ("compose_resplit", {"kind": "compose", "layers": [{"image": str(rgb)}, {"image": str(rgba), "z": 1}], "resplit": True}),
            ("copyreview", {"kind": "copyreview", "takes": [str(rgb)], "works": [str(rgb2)], "max_distance": 6}),
            ("cutout_flat", {"kind": "cutout", "input": str(rgb), "engine": "flat"}),
            ("cutout_alpha", {"kind": "cutout", "input": str(rgba), "engine": "alpha"}),
            ("cutoutrig", {
                "kind": "cutoutrig", "images": [str(rgba), str(rgba2)], "masks": [str(mask)],
                "layers": {"body": {"image": 0, "mask": 0}, "arm": {"image": 1}},
                "bones": {"root": {"pivot": [32, 32]}, "arm_b": {"parent": "root", "pivot": [40, 32], "keys": [{"frame": 0, "angle": -10}, {"frame": 2, "angle": 10}]}},
                "parts": {"torso": {"layer": "body", "bone": "root"}, "sleeve": {"layer": "arm", "bone": "arm_b"}},
                "facings": {"front": {"order": ["torso", "sleeve"]}},
                "count": 4, "fps": 8, "loop": True,
            }),
            ("damage", {"kind": "damage", "images": [str(rgba)], "decals": [str(rgba2)], "stamps": [{"state": "worn", "uv": [0.2, 0.2, 0.5, 0.5], "paint": {"albedo": 0}}]}),
            ("finish", {"kind": "finish", "input": str(rgb), "sharpen": 0.4}),
            ("inkpaint_keys", {"kind": "inkpaint", "input": str(rgba), "key_ink": str(rgba), "key_paint": str(rgb)}),
            ("inkpaint_extract", {"kind": "inkpaint", "input": str(rgba), "extract": {"paper_tolerance": 20, "ink_min": 100, "gap_px": 2}}),
            ("layerclean", {"kind": "layerclean", "layerset": str(real_layerset), "input": str(rgb)}),
            ("layeredge_none", {"kind": "layeredge", "input": str(rgb), "mask": str(mask), "engine": "none"}),
            ("layeredge_hard", {"kind": "layeredge", "input": str(rgb), "mask": str(mask), "engine": "hard"}),
            ("layeredge_given", {"kind": "layeredge", "input": str(rgb), "mask": str(mask), "engine": "given"}),
            ("layeredge_outline", {"kind": "layeredge", "input": str(rgb), "mask": str(mask), "engine": "outline_cpu"}),
            ("layeredge_trimap", {"kind": "layeredge", "input": str(rgb), "mask": str(mask), "trimap": str(trimap), "engine": "trimap_cpu"}),
            ("layerexport", {"kind": "layerexport", "layerset": str(real_layerset)}),
            ("layerfill_cpu", {"kind": "layerfill", "layerset": str(real_layerset), "input": str(rgb), "engine": "cpu"}),
            ("layerorder", {"kind": "layerorder", "input": str(rgb), "elements": str(real_elements)}),
            ("layershadow_cpu", {"kind": "layershadow", "layerset": str(real_layerset), "input": str(rgb), "elements": str(real_elements), "engine": "cpu", "ground": "rebuild"}),
            ("layerwork_give_to", {"kind": "layerwork", "layerset": str(real_layerset), "input": str(rgb), "do": "give_to", "layer": ls_names[0], "give_to": [{"box": [0, 0, 6, 6], "to": ls_names[-1]}]}),
            ("line_split", {"kind": "line_split", "input": str(rgba)}),
            ("livesplash", {"kind": "livesplash", "layerset": str(real_layerset), "motions": {ls_names[-1]: "breathe"} if ls_names else {"foreground": "breathe"}}),
            ("mapatlas", {"kind": "mapatlas", "albedo": [str(rgba), str(rgba2)]}),
            ("meshparts", {"kind": "meshparts", "parts": {"Band": {"rings": [[0, 0, 0, 0.3, 0.2], [0, 0.2, 0, 0.26, 0.18]], "color": "#C06628"}}}),
            ("mixpreview", {"kind": "mixpreview", "dialogue": [str(wav)], "music": [str(wav2)]}),
            ("modsprite", {
                "kind": "modsprite", "images": [str(rgba), str(rgba2)], "size": [64, 64],
                "sockets": {"root": [32, 32]}, "order": ["body", "top"],
                "items": {"base": {"image": 0, "slot": "body", "socket": "root", "anchor": [32, 32]},
                          "hat": {"image": 1, "slot": "top", "socket": "root", "anchor": [32, 32]}},
                "looks": {"a": {"items": ["base", "hat"]}},
            }),
            ("pairedanim", {"kind": "pairedanim", "a": str(real_sockets), "b": str(real_sockets), "contacts": [{"a": 0, "b": 0, "points": [["hand", "grip"]]}]}),
            ("phototile", {"kind": "phototile", "input": str(rgb), "corners": [[4, 4], [60, 4], [60, 60], [4, 60]], "metres": [0.2, 0.2], "ppm": 160}),
            ("recolour", {"kind": "recolour", "input": str(rgba), "mask": str(mask), "hue": 90}),
            ("relight", {"kind": "relight", "input": str(rgb), "albedo": str(rgb), "normal": str(normal), "depth": str(depth), "lights": [{"direction": [-0.5, 0.5, 0.6], "colour": "#ffd9a0", "intensity": 0.8}], "ambient": [0.2, 0.2, 0.3]}),
            ("sampleedit", {"kind": "sampleedit", "input": str(wav)}),
            ("secmotion", {
                "kind": "secmotion", "count": 4, "fps": 8,
                "bones": [{"name": "root", "at": [32, 32], "length": 10, "angle": 90, "keys": [{"frame": 0, "y": 0}, {"frame": 2, "y": 4}]}],
                "springs": [{"name": "cape", "parent": "root", "attach": [4, 0], "links": 2, "link_length": 8, "rest_angle": 110, "stiffness": 120, "damping": 10, "gravity": 150}],
            }),
            ("sockettrack", {"kind": "sockettrack", "input": str(atlas_json), "anchors": {"center": [{"frame": 0, "x": 0.5, "y": 0.5}]}}),
            ("splat", {"kind": "splat", "input": str(ply_bin), "arc": 16, "frames": 4, "size": 64}),
            ("stereorelief", {"kind": "stereorelief", "left": str(rgb), "right": str(rgb2), "calibration": {"focal_px": 100, "baseline_m": 0.08}, "disparities": 16}),
            ("surfaceflow", {"kind": "surfaceflow", "input": str(rgb), "arrows": [[0, 0, 8, 4]]}),
            ("terrain", {"kind": "terrain"}),
            ("textblock_cpu", {"kind": "textblock", "input": str(rgb), "mode": "remove", "mask": str(mask), "fill": "cpu"}),
            ("tpjson", {"kind": "tpjson", "input": str(atlas_json)}),
            ("transform", {"kind": "transform", "input": str(rgba), "ops": [{"op": "flip", "axis": "x"}]}),
            ("transition", {"kind": "transition", "clips": [str(atlas_json), str(atlas_json)]}),
            ("uikit_full", {"kind": "uikit", "input": str(rgba), "margins": [8, 8, 8, 8]}),
            ("uikit_lo", {"kind": "uikit", "input": str(rgba), "margins": [8, 8, 8, 8], "layout_only": True}),
            ("voicefx", {"kind": "voicefx", "input": str(wav)}),
            ("webimage", {"kind": "webimage", "input": str(rgb)}),
            ("webimage_anim", {"kind": "webimage", "input": str(frames_dir), "animation": {"format": "webp", "durations_ms": [125, 125, 125, 125], "alpha": "straight", "color": "srgb"}}),
        ]
        rig = next(step for label, step in cases if label == "cutoutrig")
        cases.extend([
            ("cutoutrig_one_opaque", {**rig, "images": [str(rgb), str(rgb2)], "count": 1, "masks": [],
                                      "layers": {"body": {"image": 0}, "arm": {"image": 1}},
                                      "bones": {"root": {"pivot": [32, 32]},
                                                "arm_b": {"parent": "root", "pivot": [40, 32]}}}),
            ("layerexport_ora_only", {"kind": "layerexport", "layerset": str(real_layerset), "formats": ["ora"]}),
            ("measure3d_picture", {"kind": "measure3d", "picture": str(rgba)}),
        ])
        if glb is not None:
            cases.extend(workbench_cases(td))
            cases.extend([
                ("glbcheck", {"kind": "glbcheck", "input": str(glb)}),
                ("branching", {"kind": "branching"}),
                ("clothbake", {"kind": "clothbake", "pins": [0, 4, 8]}),
                ("glbmaps", {"kind": "glbmaps", "input": str(glb), "base_color": str(rgb)}),
                ("haircards", {"kind": "haircards", "cards": 2, "width": 0.18, "guides": [[[0, 0.6, 0], [0.02, 0.3, 0.1], [0.1, 0, 0.07]], [[0.03, 0.6, 0], [0.06, 0.1, 0.1]]]}),
                ("modular", {"kind": "modular", "part": "wall", "width": 2, "height": 2, "depth": 0.2, "bays": 2}),
                ("scene3d", {"kind": "scene3d", "models": [str(glb)]}),
                ("vat", {"kind": "vat", "meshes": [str(glb), str(glb)]}),
            ])
            if find_command("gltfpack"):
                cases.append(("glbpack", {"kind": "glbpack", "input": str(glb)}))
        if find_command("fc-match"):
            cases.append(("accessibility", {"kind": "accessibility", "captions": str(cues_list), "labels": ["Continue", "Settings"], "width": 160, "height": 40}))
        if ffmpeg:
            cases.extend([
                ("audiopack", {"kind": "audiopack", "input": str(wav), "formats": ["wav", "ogg"]}),
                ("adaptive", {"kind": "adaptive", "stems": [str(wav), str(wav2)], "bpm": 120, "bars": 2}),
                ("audiorepair_afftdn", {"kind": "audiorepair", "input": str(wav), "mode": "afftdn"}),
                ("spatialsound", {"kind": "spatialsound", "input": str(wav)}),
            ])
        if mp4_audio and mp4_silent:
            cases.extend([
                ("vid2sheet", {"kind": "vid2sheet", "input": str(mp4_silent), "fps": 4}),
                ("videocut_audio", {"kind": "videocut", "clips": [str(mp4_audio)], "keep_audio": True}),
                ("videocut_silent", {"kind": "videocut", "clips": [str(mp4_silent)], "keep_audio": True}),
                ("videocut_noaudio", {"kind": "videocut", "clips": [str(mp4_audio)], "keep_audio": False}),
                ("videoexport", {"kind": "videoexport", "input": str(mp4_audio)}),
                ("videofoley", {"kind": "videofoley", "video": str(mp4_silent), "samples": [str(wav)], "zones": [{"rect": [0.2, 0.2, 0.5, 0.5], "clips": [0]}]}),
            ])
        if find_command("ktx"):
            cases.append(("ktx2", {"kind": "ktx2", "input": str(rgb)}))
        with patch.object(sys, "path", [str(runtime_path("packages/delivery")), *sys.path]):
            has_ocio = importlib.util.find_spec("PyOpenColorIO") is not None
        if has_ocio:
            cases.append(("colordeliver", {"kind": "colordeliver", "input": str(rgb),
                                           "source": "sRGB Encoded Rec.709 (sRGB)", "working": "ACEScg",
                                           "display": "sRGB - Display", "view": "Un-tone-mapped"}))
        if vectorise.load_resvg() is not None:
            cases.append(("vectorise", {"kind": "vectorise", "input": str(rgba)}))

        covered = {step["kind"] for _, step in cases} | HOST_DEPENDENT
        self.assertEqual((set(art_main.ROUTE) | set(registry.PLUGINS)) - covered, OUTSIDE_WALK)
        with (patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}),
              patch.object(art_main, "run", side_effect=AssertionError("audit must call workers directly")),
              patch.object(art_main, "OUT", td / "unexpected-project-run")):
            for label, raw_step in cases:
                step = {"id": "walk", "seed": 17, **raw_step}
                kind = step["kind"]
                dest = td / "runs" / label
                dest.mkdir(parents=True)
                with self.subTest(case=label, kind=kind):
                    is_plugin = kind in registry.PLUGINS
                    if is_plugin:
                        registry.validate(step)
                        declared_reg = registry.outputs(step, resolve=resolve)
                        mod = registry.run_module(kind)
                        job = registry.normalize(step)
                        out_path = Path(mod.run(job, dest, resolve, no_render))
                        if "25d.json" in declared_reg:
                            rec = mod.asset(job, out_path, {"kind": kind, "seed": 17, "code_sha256": "x", "inputs": [], "models": []})
                            (dest / "25d.json").write_text(json.dumps(rec), encoding="utf-8")
                    else:
                        contract.step(step, {}, local=resolve)
                        route = art_main.ROUTE[kind]
                        worker = getattr(importlib.import_module(route), route)
                        out_path = Path(worker(dict(step), dest, resolve, no_render))

                    declaration = contract.declaration(step, {}, local=resolve)
                    declared = declaration["outputs"]
                    optional = contract.optional_outputs(step, {}, local=resolve)
                    declared_leaves = {k for k in declared if k}
                    declared_dirs = {k for k, v in declared.items() if k and v == "directory"}
                    dynamic = set()
                    if kind == "tpjson":
                        dynamic.update(registry.run_module(kind).extra_outputs(registry.normalize(step), out_path))
                    elif kind == "flipbook":
                        doc = json.loads(out_path.read_text(encoding="utf-8"))
                        dynamic.update(p["image"] for p in (doc.get("pages") or [doc]) if "image" in p)
                        dynamic.update(p.name for p in dest.glob("flipbook.tp*.json"))
                    elif kind == "atlaspack":
                        doc = json.loads(out_path.read_text(encoding="utf-8"))
                        dynamic.update(pg["image"] for pg in doc.get("meta", {}).get("pages", []) if "image" in pg)

                    written = sorted(
                        p.relative_to(dest).as_posix()
                        for p in dest.rglob("*")
                        if p.is_file()
                    )
                    undeclared = [
                        leaf for leaf in written
                        if leaf not in declared_leaves and leaf not in dynamic
                        and not any(leaf.startswith(d + "/") for d in declared_dirs)
                    ]
                    self.assertEqual(undeclared, [], f"{label} ({kind}) left undeclared files: {undeclared}")
                    missing = [
                        leaf for leaf in sorted(declared_leaves - optional)
                        if not ((dest / leaf).is_dir() if declared[leaf] == "directory" else (dest / leaf).is_file())
                    ]
                    self.assertEqual(missing, [], f"{label} ({kind}) missed required declared outputs: {missing}")

                    for leaf in ADDRESSABLE.get(kind, set()) & declared_leaves:
                        self.assertEqual(contract.reference(f"@walk/{leaf}", {"walk": declaration}),
                                         (leaf, declared[leaf]))
        self.assertFalse((td / "unexpected-project-run").exists())
