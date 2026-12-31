"""source_recipe and source_fill: settings to recipe, prompt parts, graphs, and the fill passes without a GPU."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import layer_fill_model as lfm  # noqa: E402
import layer_steps  # noqa: E402
import source_recipe as sr  # noqa: E402

TEXT = ("score_9, score_8_up BREAK a red robot, robot arm, sunset, ink drawing <lora:Ink:0.6>\n"
        "Negative prompt: blurry\n"
        "Steps: 30, Sampler: DPM++ 2M Karras, CFG scale: 6.5, Seed: 5, Size: 512x768, Model hash: aaaaaaaaaa, Model: base, "
        "Clip skip: 2, Denoising strength: 0.5, Hires upscale: 2, Hires steps: 12, Hires upscaler: Latent, "
        'Lora hashes: "Ink: bbbbbbbbbbbb", Version: v1.9.0')
ROWS = [{"file": "base/base.safetensors", "folder": "checkpoints", "sha256": "a" * 64, "version": "11", "base": "pony", "words": [],
         "title": "Base"},
        {"file": "ink/ink.safetensors", "folder": "loras", "sha256": "c" * 64, "autov3": "b" * 12, "version": "12", "base": "pony",
         "words": ["ink drawing"], "title": "Ink"}]


def kinds(graph):
    return [n["class_type"] for n in graph.values()]


class Recipe(unittest.TestCase):
    def make(self, text=TEXT, rows=ROWS):
        return sr.from_image({"meta": sr.parse_parameters(text)}, rows=rows, online=False)

    def test_a1111_text(self):
        r = self.make()
        self.assertEqual((r["engine"], r["checkpoint"], r["loras"]), ("source", "base/base.safetensors",
                                                                      [{"file": "ink/ink.safetensors", "weight": 0.6}]))
        self.assertEqual((r["sampler"], r["scheduler"], r["cfg"], r["steps"], r["seed"], r["clip_skip"], r["size"]),
                         ("dpmpp_2m", "karras", 6.5, 30, 5, 2, [512, 768]))
        self.assertEqual(r["hires"], {"scale": 2.0, "steps": 12, "denoise": 0.5, "upscaler": "Latent"})
        self.assertEqual(r["facts"]["missing"], [])
        self.assertIsNone(lfm.check_recipe(r))

    def test_resources_with_commas_are_read_as_json(self):
        meta = sr.parse_parameters("cat\nNegative prompt: \nSteps: 20, Sampler: Euler, Civitai resources: "
                                   '[{"type":"checkpoint","modelVersionId":11},{"type":"lora","weight":0.4,"modelVersionId":12}], '
                                   "Seed: 9")
        self.assertEqual((len(meta["civitaiResources"]), meta["seed"]), (2, 9))

    def test_png_and_exif(self):
        from PIL import Image, PngImagePlugin
        with tempfile.TemporaryDirectory() as tmp:
            info = PngImagePlugin.PngInfo()
            info.add_text("parameters", TEXT)
            Image.new("RGB", (8, 8)).save(Path(tmp) / "a.png", pnginfo=info)
            for code in ("utf-16-be", "utf-16-le"):
                exif = Image.Exif()
                exif.get_ifd(0x8769)[0x9286] = b"UNICODE\0" + TEXT.encode(code)
                Image.new("RGB", (8, 8)).save(Path(tmp) / f"{code}.jpg", exif=exif)
            Image.new("RGB", (8, 8)).save(Path(tmp) / "bare.png")
            for name in ("a.png", "utf-16-be.jpg", "utf-16-le.jpg"):
                self.assertEqual(sr.read(Path(tmp) / name)["meta"]["seed"], 5, name)
            self.assertIsNone(sr.read(Path(tmp) / "bare.png"))

    def test_missing_weights_are_named(self):
        r = self.make(rows=[dict(ROWS[0], sha256="d" * 64, version="99"), ROWS[1]])
        self.assertEqual(r["checkpoint"], "base/base.safetensors")          # same kin stands in, and says so
        self.assertEqual(r["facts"]["missing"][0]["stand_in"], "base/base.safetensors")
        r = self.make(rows=[ROWS[1]])
        self.assertIsNone(r["engine"])
        self.assertEqual(r["facts"]["missing"][0]["kind"], "checkpoint")

    def test_another_version_of_a_lora_stands_in_and_is_named(self):
        r = self.make(rows=[ROWS[0], dict(ROWS[1], file="ink/Ink_v2.safetensors", autov3=None, version="77")])
        self.assertEqual((r["loras"][0]["file"], r["facts"]["missing"][0]["stand_in"]), ("ink/Ink_v2.safetensors",) * 2)

    def test_prompt_parts(self):
        p = self.make()["parts"]
        self.assertEqual((p["style"], p["scene"], p["subject"]),
                         (["score_9", "score_8_up", "ink drawing"], ["sunset"], ["a red robot", "robot arm"]))
        p = sr.split_prompt("detailed photo close up of a strawberry shaped like a kitten, natural light")
        self.assertEqual((p["style"], p["subject"]), (["detailed photo", "natural light"], ["strawberry shaped like a kitten"]))

    def test_scene_words_leave_the_subject_out(self):
        positive, negative = sr.words(self.make(), None, ["backdrop", "rocks_left"])
        self.assertNotIn("robot", positive)
        self.assertIn("rocks", positive)
        self.assertIn("a red robot", negative)
        self.assertIn("nude", negative)

    def test_a_class_word_is_not_asked_for(self):
        positive, _ = sr.words(self.make(), None, ["background", "furniture", "table"], ["furniture"])
        self.assertNotIn("furniture", positive)                # a table's layer named so made the model draw a chair
        self.assertIn("table", positive)

    def test_a_picture_without_settings_gets_the_edit_model(self):
        from unittest import mock
        row = {"file": "k.safetensors", "folder": "diffusion_models", "family": "klein", "profile": "klein"}
        with mock.patch.object(sr, "shipped", lambda *a, **k: row):
            plain = sr.plain()
            self.assertIsNone(lfm.check_recipe(plain, "auto"))
            plans = lfm.attempts("source", 17, self.make())
        self.assertEqual([(p["attempt"], p["engine"]) for p in plans], [("first", "shared")])
        self.assertIn("filled with FLUX.2 Klein", layer_steps.fill_warnings("source", {"found": False}, [], recipe=plain)[0])
        self.assertIn("Remove the person and the cat", sr.removal(["figure", "cat"])[0])

    def test_the_default_is_klein_also_where_it_is_not_installed(self):
        from unittest import mock
        with mock.patch.object(sr, "shipped", lambda *a, **k: None):
            plain = sr.plain()
        self.assertEqual((plain["family"], sr.drawn_by(plain)), ("klein", "klein"))
        self.assertTrue(sr.is_stock(plain))
        self.assertIsNone(lfm.check_recipe(plain, "auto"))
        self.assertFalse(sr.is_stock(self.make()))
        plans = lfm.attempts("source", 17, plain)
        self.assertEqual([(p["attempt"], p["engine"], p["seed"]) for p in plans], [("first", "shared", 17)])
        self.assertEqual(layer_steps.fill_licence("source", plain)["license"].lower(), "apache-2.0")

    def test_graphs(self):
        r = self.make()
        draw = kinds(sr.graph(r, hires=True))
        self.assertEqual((draw.count("KSampler"), draw.count("ConditioningConcat"), draw.count("LoraLoader")), (2, 1, 1))
        fill = sr.graph(r, image="x.png", size=(512, 512), denoise=0.7)
        self.assertEqual(fill["1"]["class_type"], "LoadImage")
        self.assertIn("SetLatentNoiseMask", kinds(fill))
        self.assertNotIn("<lora", json.dumps(fill))
        flux = sr.graph({**r, "family": "flux", "folder": "checkpoints", "cfg": 3.5})
        self.assertIn("FluxGuidance", kinds(flux))


class Fill(unittest.TestCase):
    def job(self):
        import numpy as np
        from layerset import LayerSet
        import layer_fill
        ls = LayerSet(128, 128)

        def add(name, colour, box, **kw):
            rgba = np.zeros((128, 128, 4), np.uint8)
            x0, y0, x1, y1 = box
            rgba[y0:y1, x0:x1] = (*colour, 255)
            ls.add(name, rgba, **kw)
        add("backdrop", (90, 120, 200), (0, 0, 128, 128), role="background")
        add("wall", (150, 90, 60), (0, 40, 128, 90), role="element")
        add("robot_body", (200, 40, 40), (40, 20, 90, 120), role="figure")
        add("head", (220, 80, 80), (50, 24, 80, 60), role="part")
        source = ls.composite()
        filled, _ = layer_fill.fill_layers(ls, method="auto", extent="hull", threshold=0.5)
        return {"layers": filled, "source": source}

    def run_fill(self, state="ok", check=None, **job):
        import numpy as np
        from PIL import Image
        calls = []

        def runner(steps, seed):
            calls.append(list(steps))
            reports, dirs = {}, {}
            for s in steps:
                base = Path(s.get("input") or s["graph"]).parent
                d = base / f"out_{len(calls)}_{s['id']}"
                d.mkdir(parents=True, exist_ok=True)
                src_p = s.get("input") or s["files"][0]
                with Image.open(src_p) as im:
                    arr = np.asarray(im.convert("RGB")).copy()
                    h, w = arr.shape[:2]
                    arr[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = (90, 120, 200)
                    Image.fromarray(arr).save(d / ("retouched.png" if s["kind"] == "repaint" else "pass-01.png" if s["kind"] == "edit" else "layered.png"))
                reports[s["id"]], dirs[s["id"]] = {"state": state, "error": "no model"}, d
            return reports, dirs
        job = {**self.job(), **job}
        before = {la.name: la.rgba.copy() for la in job["layers"].layers}
        with tempfile.TemporaryDirectory() as tmp:
            options = dict(engine="source", recipe=Recipe().make(), runner=runner, code_root=tmp)
            if check is None:
                lfm.refine([job], **options)
            else:
                lfm.guarded([job], check=check, **options)
        self.assertTrue(np.array_equal(job["layers"].composite(), job["source"]))
        return job, before, calls

    def test_unchecked_plate_report_can_be_written_to_fill_json(self):
        job, _, _ = self.run_fill(check="off")
        report = json.loads(json.dumps(job["report"], allow_nan=False))
        self.assertEqual(report["wall"]["plate"], "scene")
        self.assertGreater(report["backdrop"]["pixels"], 0)

    def test_only_limits_the_pass(self):
        job, _, calls = self.run_fill(only={"robot_body"})
        self.assertEqual(list(job["report"]), ["robot_body"])
        self.assertTrue(calls)

    def test_failure_keeps_the_cpu_fill(self):
        import numpy as np
        job, before, _ = self.run_fill(state="error")
        self.assertTrue(all("error" in v and not v["pixels"] for v in job["report"].values()))
        self.assertTrue(all(np.array_equal(la.rgba, before[la.name]) for la in job["layers"].layers))

    def test_cut_objects_are_asked_for_whole(self):
        said = sr.words(Recipe().make(), None, ["backdrop", "table", "bowl_left"], ["bowl_left", "table"])[0]
        self.assertIn("whole bowl standing on the table", said)


class Leftover(unittest.TestCase):
    def test_glow_leaves_the_backdrop_and_the_picture_stays(self):
        import numpy as np
        from scipy import ndimage
        from layerset import LayerSet
        ls = LayerSet(400, 400)
        body = np.zeros((400, 400, 4), np.uint8)
        body[120:280, 150:250] = (200, 60, 60, 255)
        away = ndimage.distance_transform_edt(body[..., 3] == 0)
        glow = np.clip(1 - away / 14, 0, 1)[..., None] * (0, 120, 140)
        back = np.dstack([np.rint((20, 22, 26) + glow), np.full((400, 400), 255)]).astype(np.uint8)
        ls.add("backdrop", back, role="background")
        ls.add("robot_body", body, role="figure")
        before = np.asarray(ls.composite()).astype(int)
        filled, report = layer_steps.fill(ls, ls.composite())
        self.assertLessEqual(np.abs(np.asarray(filled.composite()).astype(int) - before).max(), 2)
        near = (away > 0) & (away < 6)
        self.assertLess(filled.get("backdrop").rgba[near, 1].mean(), 40)       # was over 90
        self.assertGreater(filled.get("robot_body").alpha[near].mean(), 40)    # the glow went with the subject
        self.assertGreater(report["leftovers"]["pixels"], 0)
        kept, report = layer_steps.fill(ls, ls.composite(), leftovers=False)
        self.assertNotIn("leftovers", report)

    def test_a_shelf_behind_the_subject_stays_scenery(self):
        import numpy as np
        from layerset import LayerSet
        import layer_leftover
        ls = LayerSet(600, 600)
        body, back = np.zeros((600, 600, 4), np.uint8), np.full((600, 600, 4), (120, 110, 100, 255), np.uint8)
        body[150:450, 250:350] = (200, 60, 60, 255)
        back[280:290, :250] = (30, 20, 20, 255)                 # the shelf runs on to the edge of the picture
        back[200:210, 350:366] = (250, 250, 250, 255)           # a strand of the subject ends near it
        ls.add("backdrop", back, role="background")
        ls.add("robot_body", body, role="figure")
        found = layer_leftover.find(ls, {"robot_body"})
        self.assertFalse(found[283:287, :240].any())
        self.assertTrue(found[202:208, 352:364].all())

    def test_the_floor_under_the_shadow_is_drawn_anew(self):
        import numpy as np
        from layerset import LayerSet
        ls, body = LayerSet(400, 400), np.zeros((400, 400, 4), np.uint8)
        body[100:250, 150:250] = (200, 60, 60, 255)
        floor = np.full((400, 400, 4), (180, 150, 120, 255), np.uint8)
        floor[250:300, 150:330, :3] = (90, 120, 255)            # what a wrong separation left under the shadow
        shade = np.zeros((400, 400, 4), np.uint8)
        shade[250:300, 150:330] = (130, 110, 90, 255)
        ls.add("backdrop", floor, role="background")
        ls.add("shadow", shade, role="shadow", blend="multiply", source={"caster": "robot_body"})
        ls.add("robot_body", body, role="figure")
        picture = np.asarray(ls.composite()).astype(int)
        filled, _ = layer_steps.fill(ls, ls.composite())
        self.assertLessEqual(np.abs(np.asarray(filled.composite()).astype(int) - picture).max(), 2)
        now = filled.get("backdrop").rgba[262:290, 165:315, :3].astype(int)
        self.assertLess(np.abs(now - (180, 150, 120)).max(), 25)
        self.assertEqual((filled.get("robot_body").alpha[262:290, 165:315] > 0).sum(), 0)
        other = ls.copy()                                       # the shadow of a thing that stays is not touched
        other.get("shadow").source = {"caster": "tree"}
        kept, _ = layer_steps.fill(other, ls.composite())
        self.assertTrue(np.array_equal(kept.get("shadow").rgba[..., 3], shade[..., 3]))

    def test_redrawn_texture_gives_the_subject_no_veil(self):
        import numpy as np
        from layerset import LayerSet
        import layer_leftover
        rng, ls = np.random.default_rng(3), LayerSet(400, 400)
        grain = lambda: np.dstack([np.rint(np.repeat(rng.normal(120, 25, (400, 400, 1)), 3, 2)).clip(0, 255),  # noqa: E731
                                   np.full((400, 400), 255)]).astype(np.uint8)
        body, old = np.zeros((400, 400, 4), np.uint8), grain()
        body[100:300, 150:250] = (200, 60, 60, 255)
        old[180:192, 250:275, :3] = 250                         # a real strand
        ls.add("backdrop", old, role="background")
        ls.add("robot_body", body, role="figure")
        picture, taken = np.asarray(ls.composite())[..., :3].astype(int), np.zeros((400, 400), bool)
        taken[100:300, 250:280] = True
        cover = (body[..., 3] > 0).astype(float)
        state = {"mask": taken, "owner": np.where(taken, 0, -1), "names": ["robot_body"], "rim": taken & False,
                 "before": {"backdrop": old[taken].copy()}, "picture": picture.astype(np.uint8), "cover": cover,
                 "dark": taken & False, "shadows": {}}
        ls.get("backdrop").rgba[taken] = grain()[taken]         # the model drew the wall anew
        layer_leftover.soften(ls, state)
        veil = ls.get("robot_body").alpha
        self.assertLess((veil[210:290, 258:272] > 0).mean(), 0.05)
        self.assertGreater((veil[182:190, 255:272] > 60).mean(), 0.9)
        self.assertLessEqual(np.abs(np.asarray(ls.composite())[..., :3].astype(int) - picture).max(), 2)

    def test_scenery_drawn_a_little_elsewhere_stays_scenery(self):
        import numpy as np
        from layerset import LayerSet
        import layer_leftover
        ls, old, body = LayerSet(400, 400), np.full((400, 400, 4), 255, np.uint8), np.zeros((400, 400, 4), np.uint8)
        old[..., :3] = (225, 215, 200)
        old[200:206, :, :3] = 30                                # a rail that runs on behind the subject
        body[100:300, 150:250] = (200, 60, 60, 255)
        front = np.zeros((400, 400, 4), np.uint8)
        front[340:380, 240:380] = (40, 120, 40, 255)
        ls.add("backdrop", old, role="background")
        ls.add("plant", front, role="element")
        ls.add("robot_body", body, role="figure")
        picture, taken = np.asarray(ls.composite())[..., :3].astype(int), np.zeros((400, 400), bool)
        taken[100:300, 250:258] = True
        state = {"mask": taken, "owner": np.where(taken, 0, -1), "names": ["robot_body"], "rim": taken & False,
                 "before": {n: ls.get(n).rgba[taken].copy() for n in ("backdrop", "plant")},
                 "picture": picture.astype(np.uint8), "cover": (body[..., 3] > 0).astype(float),
                 "dark": taken & False, "shadows": {}}
        new = old.copy()
        new[..., :3] = (221, 211, 196)                          # a shade darker, the rail 14 px higher
        new[186:192, :, :3] = 30
        ls.get("backdrop").rgba[taken] = new[taken]
        ls.get("plant").rgba[250:300, 250:258] = (40, 120, 40, 255)     # shape the fill guessed for the plant
        layer_leftover.soften(ls, state)
        self.assertLess((ls.get("robot_body").alpha[taken] > 0).mean(), 0.02)
        self.assertEqual(int(ls.get("plant").alpha[taken].max()), 0)
        self.assertLessEqual(np.abs(np.asarray(ls.composite())[..., :3].astype(int) - picture).max(), 2)

    def test_a_faint_ghost_leaves_plain_paper(self):
        import numpy as np
        from layerset import LayerSet
        ls, body = LayerSet(400, 400), np.zeros((400, 400, 4), np.uint8)
        paper = np.full((400, 400, 4), 254, np.uint8)
        paper[..., 3], paper[96:304, 146:254, :3] = 255, 249     # the halo the picture has round its figure
        paper[340:360, 40:80, :3] = 30                          # a signature
        body[100:300, 150:250] = (200, 60, 60, 255)
        ls.add("backdrop", paper, role="background")
        ls.add("robot_body", body, role="figure")
        picture = np.asarray(ls.composite())[..., :3].astype(int)
        out, _ = layer_steps.fill(ls, ls.composite())
        left = out.get("backdrop").rgba[..., :3].astype(int)
        self.assertLessEqual(np.abs(left[80:320, 130:270] - 254).max(), 2)
        self.assertEqual(int(left[350, 60].max()), 30)
        self.assertLessEqual(np.abs(np.asarray(out.composite())[..., :3].astype(int) - picture).max(), 2)

    def test_guessed_shape_that_shows_something_else_is_dropped(self):
        import numpy as np
        from layerset import LayerSet
        import layer_leftover
        rng, ls = np.random.default_rng(3), LayerSet(400, 400)
        lawn, pot, body, front = (np.zeros((400, 400, 4), np.uint8) for _ in range(4))
        lawn[:] = (120, 160, 80, 255)
        pot[200:300, 50:150] = (150, 80, 60, 255)
        body[100:300, 140:260] = np.dstack([rng.integers(90, 170, (200, 120, 3)), np.full((200, 120), 255)])
        front[260:400, 200:330] = (40, 60, 160, 255)
        ls.add("backdrop", lawn, role="background")
        ls.add("pot", pot, role="element")
        ls.add("robot_body", body, role="figure")
        ls.add("box", front, role="element")
        cut = {la.name: la.alpha.copy() for la in ls.layers}
        ls.get("pot").rgba[200:300, 150:170] = (150, 80, 60, 255)       # the pot goes on behind the figure
        ls.get("pot").rgba[200:300, 170:200] = (122, 158, 82, 255)      # and here the drawing shows lawn
        ls.get("robot_body").rgba[300:340, 200:260] = (130, 130, 130, 255)      # a flat grey guess under the box
        subject = {"robot_body"}
        self.assertEqual(layer_leftover.drop_guesses(ls, subject, cut, ["backdrop", "pot", "box"]), [])
        alpha = ls.get("pot").alpha
        self.assertTrue(alpha[200:300, 50:164].all() and not alpha[200:300, 176:200].any())
        self.assertEqual(ls.get("backdrop").rgba[250, 190].tolist(), [122, 158, 82, 255])    # the drawing is kept behind
        left = layer_leftover.drop_guesses(ls, subject, cut, subject)
        self.assertEqual([r["layer"] for r in left], ["robot_body"])
        self.assertTrue(np.array_equal(ls.get("robot_body").alpha, cut["robot_body"]))
        self.assertIn("could not be guessed", layer_steps.place_warnings({"left_open": left})[0])

    def test_ground_round_a_shoe_hides_nothing_of_it(self):
        import numpy as np
        from layerset import LayerSet
        import layer_fill
        yy, xx = np.mgrid[:400, :400]
        leg = (xx > 188) & (xx < 212) & (yy > 60) & (yy < 300)
        shoe = leg | (((xx - 206) / 22) ** 2 + ((yy - 300) / 12) ** 2 < 1)
        pot = ((xx - 200) ** 2 + (yy - 190) ** 2 < 40 ** 2)
        for name, front, figure, hidden in (("ground", (yy > 285) & ~shoe, shoe, False), ("pot", pot, leg & ~pot, True)):
            ls = LayerSet(400, 400)
            ls.add("backdrop", np.full((400, 400, 4), 255, np.uint8), role="background")
            for n, m, role, c in (("robot_body", figure, "figure", (200, 60, 60)), (name, front, "element", (90, 80, 70))):
                rgba = np.zeros((400, 400, 4), np.uint8)
                rgba[m] = (*c, 255)
                ls.add(n, rgba, role=role)
            with self.subTest(name):
                self.assertEqual(layer_fill.around(ls, {"robot_body"}), set() if hidden else {name})
                filled, _ = layer_steps.fill(ls, ls.composite(), reach=0)
                guessed = (filled.get("robot_body").alpha > 127) & front
                (self.assertGreater if hidden else self.assertLess)(int(guessed.sum()), 500)

    def stack(self, *rows):
        """LayerSet of a grey-blue backdrop and (name, role, bool mask, colour[, alpha]) rows; the backdrop is the flat picture."""
        import numpy as np
        from layerset import LayerSet
        picture = np.full((400, 400, 3), (150, 165, 180), np.uint8)
        for _, _, mask, colour, *_ in rows:
            picture[mask] = colour
        ls = LayerSet(400, 400)
        ls.add("backdrop", np.dstack([picture, np.full((400, 400), 255, np.uint8)]), role="background")
        for name, role, mask, colour, *alpha in rows:
            ls.add(name, np.dstack([picture, np.where(mask, alpha[0] if alpha else 255, 0).astype(np.uint8)]), role=role)
        return ls, picture

    def test_a_soft_cut_lets_go_of_a_handle_in_front(self):
        import numpy as np
        import layer_leftover
        yy, xx = np.mgrid[:400, :400]
        leg, handle = (xx > 150) & (xx < 250) & (yy > 50) & (yy < 350), (xx > 158) & (xx < 172) & (yy > 120) & (yy < 300)
        jug = (xx > 100) & (xx < 146) & (yy > 100) & (yy < 340)
        for colour, freed in (((170, 80, 40), True), ((30, 100, 60), False)):
            ls, picture = self.stack(("robot_body", "figure", leg, (30, 110, 70)))
            for la in ls.layers:                                # the jug stays in the backdrop, its handle is half in the cut
                la.rgba[jug, :3], la.rgba[handle, :3] = (170, 80, 40), colour
            ls.get("robot_body").rgba[handle, 3] = 128
            before = np.asarray(ls.composite()).copy()
            with self.subTest(freed=freed):
                own = layer_leftover.give_back(ls, {"robot_body"})
                self.assertEqual(own[handle].mean() > 0.9, freed)
                self.assertLess(own[leg & ~handle].mean(), 0.02)
                self.assertLessEqual(np.abs(np.asarray(ls.composite()).astype(int) - before).max(), 2)

    def test_the_tone_meets_the_kept_scene_without_a_step(self):
        import numpy as np
        import layer_leftover
        new, picture = np.full((200, 300, 3), 200, np.float32), np.full((200, 300, 3), 200, np.float32)
        picture[:, :100] = 140                                  # the kept half is darker than the model drew it
        new[60:62] = picture[80:82, :100].mean()
        known = np.zeros((200, 300), bool)
        known[:, 90:100] = True
        hole = np.zeros((200, 300), bool)
        hole[:, 100:] = True
        add = layer_leftover.level(new, picture, known, hole, 12)
        self.assertLess(np.abs((new + add)[100:, 100] - 140).max(), 16)
        self.assertLess(np.abs(add[:, 200:]).max(), 2)
        self.assertLess(np.abs(add[58:64, 100:] - add[100, 100:]).max(), 12)     # an ink line that moved gives no spot
        self.assertFalse(add[:, :90].any())

    def test_lent_pixels_widen_no_guess_and_the_place_is_named(self):
        import numpy as np
        yy, xx = np.mgrid[:400, :400]
        body, rim = (xx > 160) & (xx < 240) & (yy > 60) & (yy < 340), (xx > 60) & (xx < 340) & (yy > 220) & (yy < 280)
        ls, picture = self.stack(("robot_body", "figure", body & ~rim, (200, 60, 60)), ("basket", "element", rim, (190, 150, 90)))
        shade = np.zeros((400, 400, 4), np.uint8)
        shade[(xx > 40) & (xx < 360) & (yy > 280) & (yy < 330) & ~body] = (150, 150, 150, 255)
        ls.add("shadow", shade, role="shadow", blend="multiply", z=0.5)
        filled, report = layer_steps.fill(ls, ls.composite(), reach=0)
        shape = (filled.get("robot_body").alpha > 127) & rim
        self.assertGreater(int((shape & body).sum()), 0.9 * int((rim & body).sum()))
        self.assertLess(int((shape & ~body).sum()), 0.1 * int((rim & body).sum()))
        row, = report["guessed"]
        self.assertEqual((row["layer"], row["under"]), ("robot_body", ["basket"]))
        x, y, w, h = row["boxes"][0]
        self.assertTrue(abs(x - 161) < 6 and abs(y - 221) < 8 and abs(w - 79) < 12 and abs(h - 59) < 16, row)
        self.assertIn("under basket is a guess", layer_steps.place_warnings(report)[0])

    def test_depth_at_the_shared_edge_decides_where_shape_is_guessed(self):
        import numpy as np
        from scipy import ndimage
        import layer_leftover
        yy, xx = np.mgrid[:400, :400]
        ball = ((xx - 200) / 70) ** 2 + ((yy - 200) / 130) ** 2 < 1
        notch = ball & ~((xx > 225) & (yy > 130) & (yy < 190))          # a dent beside which the basket's back wall stands
        back, rim = (xx > 90) & (xx < 310) & (yy > 120) & (yy <= 250), (xx > 90) & (xx < 310) & (yy > 250) & (yy < 290)
        ls, _ = self.stack(("robot_body", "figure", notch & ~rim, (200, 60, 60)),
                           ("basket", "element", (back & ~notch) | rim, (190, 150, 90)))
        edge = ndimage.binary_dilation(notch & ~rim, iterations=layer_leftover.FRONT + 1)      # both sides' mixed pixels
        depth = np.where(rim, 0.9, np.where(notch, 0.6, 0.3))
        for told, sure in ((depth, True), (np.full((400, 400), 0.5), False)):
            with self.subTest(sure=sure):
                filled, report = layer_steps.fill(ls, ls.composite(), reach=0, depth=told)
                shape = (filled.get("robot_body").alpha > 127) & ~edge
                self.assertLess(int((shape & back).sum()), 60)
                if sure:
                    self.assertGreater(int((shape & rim).sum()), 200)
                    self.assertFalse(report["unclear"])
                else:
                    self.assertFalse((shape & rim).any())
                    self.assertEqual({(r["layer"], r["under"]) for r in report["unclear"]}, {("robot_body", "basket")})
                    self.assertIn("is unclear at", " ".join(layer_steps.place_warnings(report)))
        filled, report = layer_steps.fill(ls, ls.composite(), reach=0)      # without depth the stack order is taken at its word
        self.assertNotIn("unclear", report)

    def soft(self, wall=False):
        import numpy as np
        from scipy import ndimage
        from layerset import LayerSet
        ls, shape = LayerSet(400, 400), np.zeros((400, 400), np.float32)
        shape[120:280, 150:250] = 255
        alpha = np.rint(ndimage.gaussian_filter(shape, 4)).astype(np.uint8)
        picture = np.rint(np.array([200, 60, 60]) * (alpha[..., None] / 255) + np.array([90, 120, 150]) * (1 - alpha[..., None] / 255))
        rgba = np.dstack([picture, np.full((400, 400), 255)]).astype(np.uint8)
        ls.add("backdrop", rgba, role="background")            # a flat picture's cut: both layers hold the mixture
        ls.add("robot_body", np.dstack([rgba[..., :3], alpha]), role="figure")
        return ls, alpha, rgba

    def test_a_soft_rim_leaves_no_outline_in_the_backdrop(self):
        import numpy as np
        ls, alpha, picture = self.soft()
        filled, report = layer_steps.fill(ls, picture)
        rim = (alpha > 0) & (alpha < 254)
        self.assertGreater(np.abs(ls.get("backdrop").rgba[rim, 0].astype(int) - 90).max(), 60)
        self.assertLess(np.abs(filled.get("backdrop").rgba[rim, 0].astype(int) - 90).max(), 12)
        self.assertLess(report["outline"], 0.1)
        self.assertLessEqual(np.abs(np.asarray(filled.composite()).astype(int) - picture).max(), 2)
        now = filled.get("robot_body").alpha.astype(int)
        self.assertGreaterEqual((now[rim] - alpha[rim]).min(), -1)          # the cut's softness is kept
        self.assertLess(now[rim & (alpha < 60)].mean(), 110)


class Warn(unittest.TestCase):
    def test_a_rejected_plate_is_marked_failed(self):
        tried = [{"engine": "source", "why": ["found_person"], "cause": "sun"}]
        model = {"sun": {"used": "cpu", "why": ["found_person"], "tried": tried},
                 "backdrop": {"used": "cpu", "why": ["found_person"], "tried": tried},
                 "pole": {"used": "cpu", "why": ["ok"], "tried": [{"engine": "source", "why": ["ok"]}]},
                 "robot_body": {"used": "source", "why": ["ok"], "tried": [{"engine": "source", "why": ["ok"]}]}}
        failed = layer_steps.failed_fills(model)
        self.assertEqual(failed, [{"layers": ["backdrop", "sun"], "why": ["found_person"], "plate": True}])
        told = layer_steps.fill_warnings("source", None, failed)
        self.assertEqual(told, ["FAILED backdrop fill, simple CPU fill kept: backdrop, sun (found_person)."])

    def test_the_fallback_is_named(self):
        told = layer_steps.fill_warnings("shared", {"found": False}, [])
        self.assertIn("shared, not the picture's own model", told[0])
        missing = [{"kind": "lora", "name": "x", "why": "not listed on Civitai"}]
        told = layer_steps.fill_warnings("shared", {"found": True, "engine": None, "missing": missing}, [])
        self.assertIn("not usable here: filled with shared. Missing: lora x", told[0])
        self.assertEqual(layer_steps.fill_warnings("shared", None, []), [])          # the job named its engine

    def test_the_warning_names_the_model_that_drew(self):
        model = {"sky": {"used": "klein"}, "wall": {"used": "klein"}, "arm": {"used": "cpu", "why": ["ok"]}}
        told = layer_steps.fill_warnings("shared", {"found": False}, [], model)
        self.assertIn("filled with FLUX.2 Klein (sky, wall), not the picture's own model", told[0])
        model["wall"]["used"] = "source"
        told = layer_steps.fill_warnings("source", {"found": True, "engine": "source"}, [], model)
        self.assertEqual(told, ["Some layers were not generated by the picture's own model but by FLUX.2 Klein (sky)."])

    def test_the_run_reads_what_the_step_wrote(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(layer_steps.warnings(tmp), [])
            (Path(tmp) / "fill.json").write_text(json.dumps({"warnings": ["a"]}))
            self.assertEqual(layer_steps.warnings(tmp), ["a"])


class Limit(unittest.TestCase):
    def test_one_picture_cannot_hold_the_card(self):
        from unittest import mock
        import supplied_graph as sg
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(sg, "pinned", lambda *_: ([], [])), \
                mock.patch.object(sg, "models", lambda g: []):
            out = Path(tmp) / "out.png"
            out.write_bytes(b"x")
            graph = Path(tmp) / "g.json"
            graph.write_text(json.dumps({"1": {"inputs": {}}}))
            steps = [{"id": f"s{i}", "kind": "comfygraph", "graph": str(graph), "files": ["a.png"]} for i in range(5)]
            for limits, done in (({"passes": 2}, 2), ({"seconds": 90}, 3)):
                calls = []

                def render(graph):
                    calls.append(1)
                    return out
                render.card_seconds = lambda: 40 * len(calls)       # each pass takes 40 s of the card
                run = lfm.render_runner(tmp, render, **limits)
                reports, _ = run(steps[:3], 1)
                more, _ = run(steps[3:], 1)                        # the count goes on over retries
                self.assertEqual(len(calls), done)
                self.assertEqual(sum(r["state"] == "ok" for r in (*reports.values(), *more.values())), done)
                self.assertIn("card limit", more["s4"]["error"])


class Shipped(unittest.TestCase):
    """Pictures made with the image models Artpipe installs carry a ComfyUI graph that names only the weight file."""

    def recipe(self, file, node="UNETLoader", key="unet_name", present=True):
        from unittest import mock
        import paths
        text = "A greenhouse aisle with a gardener, rows of glass."
        graph = {"1": {"class_type": node, "inputs": {key: file}}, "2": {"class_type": "CLIPTextEncode", "inputs": {"text": text}},
                 "3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
                 "4": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "seed": 5,
                                                           "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"}}}
        with tempfile.TemporaryDirectory() as tmp:
            weight = Path(tmp) / "w"
            weight.write_bytes(b"x")
            with mock.patch.object(paths, "loader_path", lambda home, path: weight if present else Path(tmp) / "no"):
                return sr.from_image({"meta": {"comfy": {"prompt": graph}}, "width": 640, "height": 384}, rows=[], online=False)

    def test_each_family_resolves(self):
        for file, family in (("flux-2-klein-4b-fp8.safetensors", "klein"), ("z_image_turbo_int8_convrot.safetensors", "zimage"),
                             ("anima-aesthetic-v1.1.safetensors", "anime"), ("qwen_image_edit_2511_int8_convrot.safetensors", "qwenedit")):
            r = self.recipe(file)
            self.assertEqual((r["engine"], r["family"], r["profile"], r["negative"]), ("source", family, family, ""), file)
            self.assertIsNone(lfm.check_recipe(r, "source"))
            self.assertEqual(r["facts"]["missing"], [])
        r = self.recipe("sd_xl_base_1.0.safetensors", "CheckpointLoaderSimple", "ckpt_name")
        self.assertEqual((r["engine"], r["family"], r["folder"]), ("source", "sdxl", "checkpoints"))
        self.assertIsNone(self.recipe("flux-2-klein-4b-fp8.safetensors", present=False)["engine"])

    def test_the_terms_are_those_of_the_model(self):
        facts = layer_steps.fill_licence("source", self.recipe("flux-2-klein-4b-fp8.safetensors"))
        self.assertEqual((facts["license"].lower(), facts["commercial_use"]), ("apache-2.0", "yes"))
        facts = layer_steps.fill_licence("source", self.recipe("anima-aesthetic-v1.1.safetensors"))
        self.assertEqual(facts["commercial_use"], "no")

    def test_a_pouch_the_cut_left_out_is_solid_and_a_glow_is_not(self):
        import layer_leftover
        import numpy as np
        y, x = np.mgrid[:300, :300]
        far = np.hypot(y - 150, x - 150)
        pouch = np.full((300, 300, 3), 250, np.uint8)
        pouch[100:200, 100:200] = (120, 70, 40)
        glow = np.rint(250 - 170 * np.exp(-(far / 45) ** 2))[..., None].repeat(3, 2).astype(np.uint8)
        for picture, solid in ((pouch, True), (glow, False)):
            opacity = (250 - picture.min(axis=2)) / 250
            for figure in (far < 0, x < 110):               # alone, and where it goes on softly into the body
                found = layer_leftover.solid_pieces(picture, opacity, (far < 140) & ~figure, figure)
                self.assertEqual(bool(found[150, 150]), solid)
                self.assertFalse(found[far > 80].any())

    def test_an_object_takes_its_ink_line_out_of_the_layer_behind_it(self):
        import layer_leftover
        import layerset
        import numpy as np
        h, w = 300, 300
        picture = np.full((h, w, 3), (190, 200, 180), np.uint8)
        y, x = np.mgrid[:h, :w]
        dist = np.hypot(y - 150, x - 150)
        picture[dist < 63], picture[dist < 60] = (40, 20, 10), (180, 90, 50)     # a pot with an ink line, cut inside it
        ls = layerset.LayerSet(w, h)
        whole = lambda rgb, m: np.dstack([rgb, np.where(m, 255, 0).astype(np.uint8)])  # noqa: E731
        ls.add("background", whole(picture, dist < 999), role="background")
        ls.add("pot", whole(picture, dist < 60), role="element")
        states = layer_leftover.borrow(ls, set())
        self.assertEqual([s["name"] for s in states], ["pot"])
        self.assertTrue((ls.get("pot").alpha[(dist > 60) & (dist < 63)] == 255).all())
        self.assertFalse(ls.get("pot").alpha[dist > 67].any())
        ls.get("background").rgba[ls.get("pot").alpha > 0, :3] = (192, 199, 181)     # the drawn scene
        layer_leftover.repay(ls, states)
        self.assertLessEqual(int(np.abs(ls.get("background").rgba[..., :3].astype(int) - (190, 200, 180)).max()), 3)
        self.assertLessEqual(int(np.abs(np.asarray(ls.composite())[..., :3].astype(int) - picture).max()), 2)
        self.assertFalse(ls.get("pot").alpha[dist > 64.5].any())                      # plain scenery stays with the scene


class Pins(unittest.TestCase):
    def test_a_download_is_pinned_by_its_checked_hash_while_its_size_holds(self):
        from unittest import mock
        import model_records
        import paths
        import supplied_graph as sg
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "models/checkpoints/own").mkdir(parents=True)
            (home / "models/checkpoints/own/a.safetensors").write_bytes(b"12345")
            rec = {"own": {"path": "models/checkpoints/own/a.safetensors", "sha256": "AB" * 32, "bytes": 5}}
            with mock.patch.object(paths, "runtime_home", home), \
                    mock.patch.object(model_records, "fetched_records", lambda *_: rec):
                refs = [{"file": "own/a.safetensors"}]
                self.assertEqual(sg.pinned(refs, sr.fetched_pins())[1], [])
                rec["own"]["bytes"] = 6
                self.assertEqual(sr.fetched_pins(), [])
                self.assertEqual(sg.pinned(refs, sr.fetched_pins())[1][0]["cause"], "unpinned_model")

    def test_the_report_says_when_the_own_model_drew_nothing(self):
        row = {"used": "sdxl", "tried": [{"engine": "source", "why": ["engine_error"], "error": "unpinned weights"}]}
        out = layer_steps.drawn_with({"found": True}, {"sky": row})
        self.assertEqual((out["layers"], out["own_model_not_used"]), ({"sdxl": 1}, "unpinned weights"))


class Hook(unittest.TestCase):
    def test_a_named_engine_or_recipe_wins(self):
        self.assertEqual(layer_steps.own_recipe({"engine": "cpu"}, "engine", "x.png", str), (None, None))
        self.assertEqual(layer_steps.own_recipe({"recipe": {"seed": 1}}, "engine", "x.png", str), ({"seed": 1}, None))
        self.assertEqual(layer_steps.own_recipe({"engine": "source"}, "engine", None, str), (sr.plain(), {"found": False}))

    def test_klein_is_the_default_and_the_own_model_an_option(self):
        from unittest import mock
        own = {"engine": "source", "family": "sdxl", "checkpoint": "own.safetensors", "facts": {}}
        klein = {**own, "family": "klein", "stand_in": True}
        with mock.patch.object(sr, "from_image", return_value=own), mock.patch.object(sr, "plain", return_value=klein):
            self.assertEqual(layer_steps.own_recipe({}, "fill", "x.png", str), (klein, None))
            self.assertEqual(layer_steps.own_recipe({"fill": "source"}, "fill", "x.png", str)[0], own)
        layer_steps.check_fill({"fill": "source"}, "fill")

    def test_an_own_model_that_is_not_installed_stops_and_is_not_swapped(self):
        from unittest import mock
        lost = {"kind": "checkpoint", "name": "Ink XL", "why": "not installed", "stand_in": "other.safetensors"}
        own = {"engine": "source", "family": "sdxl", "checkpoint": "other.safetensors", "facts": {"missing": [lost]}}
        with mock.patch.object(sr, "from_image", return_value=own), self.assertRaisesRegex(FileNotFoundError, "Ink XL"):
            layer_steps.own_recipe({"fill": "source"}, "fill", "x.png", str)
        own["facts"]["missing"] = [{**lost, "why": sr.UNNAMED}]         # the picture names no model: a fact of the picture
        with mock.patch.object(sr, "from_image", return_value=own):
            recipe, facts = layer_steps.own_recipe({"fill": "source"}, "fill", "x.png", str)
        self.assertEqual((recipe["family"], facts["engine"]), ("klein", None))
        self.assertIn("filled with FLUX.2 Klein", layer_steps.fill_warnings("source", facts, [], recipe=recipe)[0])

    def test_a_missing_fill_model_stops_the_run_and_names_the_other_ways(self):
        from unittest import mock
        import installation
        import model_profiles
        import model_registry
        import main
        import registry
        import ways
        with mock.patch.object(model_profiles, "installed", lambda name: False):
            for kind, key in (("layerfill", "engine"), ("layerise", "fill")):
                step = registry.normalize({"id": "a", "kind": kind, "input": "x", **({"profile": "coarse"} if kind == "layerise" else {"layerset": "x"})})
                (group, _, _), = layer_steps.not_here(step, key)
                self.assertEqual(group, "edit")
                detail = ways.message(step, "it is not installed")
                for way in ("source", "cpu"):
                    self.assertIn(f"{key}={way} (", detail)
                self.assertEqual([], list(layer_steps.not_here({**step, key: "cpu"}, key)))
            with tempfile.TemporaryDirectory() as tmp:
                plan = installation.Plan(Path(tmp), model_registry.Registry(main.locks()), [step], lambda names: [])
                with self.assertRaises(RuntimeError) as caught:
                    plan.require()
        need = next(n for n in caught.exception.model_needs if n["model"] == "edit")
        self.assertIn("install --component edit", need["fix_cmd"])
        self.assertIn("fill=cpu (", str(caught.exception))
        with mock.patch.object(model_profiles, "installed", lambda name: True):
            self.assertEqual([], list(layer_steps.not_here(step, key)))

    def test_a_step_with_its_defaults_filled_in_still_reads_the_picture(self):
        import registry
        for kind, key in (("layerfill", "engine"), ("layerise", "fill")):
            step = registry.normalize({"id": "a", "kind": kind, "layerset": "x", "input": "x"})
            self.assertIsNone(layer_steps.named_engine(step, key), kind)
            self.assertEqual(layer_steps.fill_engine(step, key), lfm.DEFAULT_ENGINE)


if __name__ == "__main__":
    unittest.main()
