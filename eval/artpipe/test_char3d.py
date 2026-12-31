"""char3d element tools & generic SAM 3 mask backend: weight-free tests."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent / "char3d"
for _p in (HERE, ROOT / "tools/artpipe", ROOT / "eval/artpipe/refset"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import element_masks  # noqa: E402
import elements as refset_elements  # noqa: E402
from view_segment import boundary_f, geo_side  # noqa: E402


def figure(accessory_x, bg=255):
    """A flat-backdrop canvas with a grey figure and a small red accessory at column accessory_x."""
    img = np.full((200, 120, 3), bg, np.uint8)
    img[20:190, 40:80] = (120, 120, 130)
    img[40:50, accessory_x:accessory_x + 8] = (220, 30, 40)
    return img


class SideRule(unittest.TestCase):
    def test_front_back_and_profile(self):
        fg = np.zeros((10, 100), bool)
        fg[:, 20:80] = True
        right_of_image = np.zeros_like(fg)
        right_of_image[:, 70:78] = True
        self.assertEqual(geo_side(right_of_image, fg, 0, None), "left")
        self.assertEqual(geo_side(right_of_image, fg, 180, None), "right")
        self.assertEqual(geo_side(right_of_image, fg, 90, "kept"), "kept")
        centre = np.zeros_like(fg)
        centre[:, 48:52] = True
        self.assertEqual(geo_side(centre, fg, 0, None), "center")

    def test_boundary_f(self):
        a = np.zeros((40, 40), bool)
        a[10:30, 10:30] = True
        self.assertEqual(boundary_f(a, a), 1.0)
        self.assertLess(boundary_f(a, np.roll(a, 8, axis=1)), 0.5)


class Sam3BackendUnit(unittest.TestCase):
    """Fast weight-free tests of the generic SAM 3 mask backend and safety invariants."""

    def test_ml_python_override_must_exist(self):
        from unittest import mock
        staged = Path(sys.executable)
        with mock.patch.dict(element_masks.os.environ, {"ARTPIPE_ML_PYTHON": str(staged)}):
            self.assertEqual(element_masks.comfy_python(), staged)
        with mock.patch.dict(element_masks.os.environ, {"ARTPIPE_ML_PYTHON": str(staged) + ".missing"}):
            self.assertNotEqual(element_masks.comfy_python(), Path(str(staged) + ".missing"))

    def test_refuses_pickle_pt_checkpoints(self):
        for bad in ("sam3.pt", "sam3.pth", "weights.bin", "model.ckpt"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "safetensors"):
                element_masks.find_sam3_weights(bad)

    def test_candidate_phrases_strip_articles_and_location_clauses(self):
        cands = element_masks.candidate_phrases("bows at the ends of the braids")
        self.assertEqual(cands[0], "bows at the ends of the braids")
        self.assertIn("bows", cands)
        cands2 = element_masks.candidate_phrases("a light-blue choker")
        self.assertIn("light-blue choker", cands2)
        self.assertIn("light blue choker", cands2)

    def test_figure_mask_preserves_white_garment_highlights_on_grey_or_white_backdrop(self):
        img = np.full((120, 100, 3), 200, np.uint8)
        img[20:100, 30:70] = (140, 180, 210)
        img[40:70, 40:60] = (255, 255, 255)  # pure white bodice/underskirt inside the figure
        fg = element_masks.figure_mask(img)
        self.assertTrue(fg[55, 50], "interior white clothing was punched out")
        self.assertFalse(fg[2, 2], "grey border counted as figure")
        img[75:85, 45:55] = (200, 200, 200)
        self.assertFalse(element_masks.figure_mask(img)[80, 50], "backdrop-coloured pocket should stay open")
        self.assertTrue(element_masks.figure_mask(img, fill_holes=True)[80, 50])

    def test_select_instances_drops_superset_duplicate_and_filters_sided_pairs(self):
        fg = np.zeros((100, 100), bool)
        fg[10:90, 20:80] = True
        bangs = np.zeros_like(fg)
        bangs[10:25, 35:65] = True
        whole_hair = np.zeros_like(fg)
        whole_hair[10:80, 20:80] = True
        mask, phrase, scores = element_masks.select_instances(
            [("hair bangs", [0.85, 0.55], [bangs, whole_hair])],
            threshold=0.5,
            fg=fg,
            yaw=0,
        )
        self.assertEqual(phrase, "hair bangs")
        self.assertEqual(scores, [0.85])
        self.assertEqual(int(mask.sum()), int(bangs.sum()))

        # Left/right pair: yaw 0 has character's left on image-right.
        shoe_r = np.zeros_like(fg)
        shoe_r[80:90, 25:38] = True
        shoe_l = np.zeros_like(fg)
        shoe_l[80:90, 62:75] = True
        left_mask, _, _ = element_masks.select_instances(
            [("blue shoe", [0.88, 0.87], [shoe_r, shoe_l])],
            threshold=0.5,
            side="left",
            fg=fg,
            yaw=0,
        )
        self.assertTrue(np.array_equal(left_mask, shoe_l))

    def test_over_under_separation_and_containment_layer_order(self):
        whole = np.zeros((100, 100), bool)
        whole[30:90, 20:80] = True
        under = np.zeros((100, 100), bool)
        under[35:90, 40:60] = True
        hem = np.zeros((100, 100), bool)
        hem[84:90, 20:80] = True

        items = [
            ({"name": "full-skirt", "desc": "a full ball-gown skirt"}, whole.copy()),
            ({"name": "underskirt", "desc": "a pleated white underskirt"}, under.copy()),
            ({"name": "overskirt", "desc": "a pale-blue overskirt split open at the front"}, whole.copy()),
            ({"name": "lace-hem", "desc": "a lace hem at the bottom of the skirt"}, hem.copy()),
        ]
        unmarked = dict((el["name"], m) for el, m in element_masks.separate_over_under(items))
        self.assertTrue(np.array_equal(unmarked["overskirt"], whole))
        items[1][0]["stratum"] = "back"
        items[2][0]["stratum"] = "front"
        sep = dict((el["name"], m) for el, m in element_masks.separate_over_under(items))
        # Full skirt stays whole; overskirt excludes visible underskirt; underskirt & lace hem untouched.
        self.assertTrue(np.array_equal(sep["full-skirt"], whole))
        self.assertTrue(np.array_equal(sep["underskirt"], under))
        self.assertEqual(int((sep["overskirt"] & sep["underskirt"]).sum()), 0)
        self.assertEqual(int((sep["overskirt"] | sep["underskirt"]).sum()), int(whole.sum()))

        els = [
            {"id": "full-skirt", "layer": 40},
            {"id": "underskirt", "layer": 39},
            {"id": "overskirt", "layer": 40},
            {"id": "lace-hem", "layer": 40},
        ]
        element_masks.refine_layers_by_containment(els, {"front": sep})
        by_id = {e["id"]: e["layer"] for e in els}
        self.assertLess(by_id["full-skirt"], by_id["underskirt"])
        self.assertLess(by_id["full-skirt"], by_id["overskirt"])
        self.assertLess(by_id["full-skirt"], by_id["lace-hem"])

    def test_end_to_end_predictor_writes_separated_inventory_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            img = np.full((120, 100, 3), 200, np.uint8)
            img[20:105, 25:75] = (140, 180, 220)   # outer blue overskirt
            img[45:105, 40:60] = (248, 248, 252)   # inner white underskirt
            img[99:105, 25:75] = (230, 240, 250)   # bottom lace hem
            img_path = tmp / "front.png"
            Image.fromarray(img).save(img_path)

            whole = np.zeros((120, 100), bool)
            whole[20:105, 25:75] = True
            under = np.zeros((120, 100), bool)
            under[45:105, 40:60] = True
            hem = np.zeros((120, 100), bool)
            hem[99:105, 25:75] = True

            def fake_predictor(_pil, phrases):
                out = []
                for p in phrases:
                    low = p.lower()
                    if "underskirt" in low:
                        out.append(([0.84], [under]))
                    elif "lace" in low or "hem" in low:
                        out.append(([0.72], [hem]))
                    elif "overskirt" in low or "skirt" in low:
                        out.append(([0.79], [whole]))
                    else:
                        out.append(([], []))
                return out

            doc = {
                "views": [{"id": "front", "image": str(img_path), "yaw": 0}],
                "elements": [
                    {"id": "full-skirt", "name": "a full ball-gown skirt", "visible_yaws": [0]},
                    {"id": "underskirt", "name": "a pleated white underskirt", "visible_yaws": [0], "stratum": "back"},
                    {"id": "overskirt", "name": "a pale-blue overskirt split open at the front", "visible_yaws": [0], "stratum": "front"},
                    {"id": "lace-hem", "name": "a lace hem at the bottom of the skirt", "visible_yaws": [0]},
                ],
            }
            unmarked = {**doc, "elements": [{k: v for k, v in p.items() if k != "stratum"} for p in doc["elements"]]}
            element_masks.mask_inventory_views(unmarked, tmp, tmp / "unmarked", backend="sam3", predictor=fake_predictor)
            report = json.loads((tmp / "unmarked/segment/front_inventory.json").read_text())
            self.assertEqual(report["stratum_check"]["status"], "not checked")
            self.assertIn("Supply front and back stratum", report["stratum_check"]["reason"])
            mapped = element_masks.mask_inventory_views(
                doc, tmp, tmp / "out", backend="sam3", predictor=fake_predictor
            )
            self.assertEqual(set(mapped["front"]) >= {"full-skirt", "underskirt", "overskirt", "lace-hem"}, True)
            m_over = np.asarray(Image.open(mapped["front"]["overskirt"])) > 127
            m_under = np.asarray(Image.open(mapped["front"]["underskirt"])) > 127
            self.assertEqual(int((m_over & m_under).sum()), 0)

            # Feed the segment dir directly into inventory.py gate: 0 shared_mask conflicts!
            listing = tmp / "elements.json"
            listing.write_text(json.dumps(doc["elements"]))
            proc = subprocess.run(
                [sys.executable, str(HERE / "inventory.py"), "gate", f"--view=front={img_path}:0",
                 "--segment", str(tmp / "out/segment"), "--elements", str(listing),
                 "--out", str(tmp / "gate"), "--min-area", "10"],
                capture_output=True, text=True, check=False,
            )
            verdict = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual((proc.returncode, verdict["unexplained"], verdict["masks"]), (0, 0, 4), verdict)


class Gate(unittest.TestCase):
    def run_gate(self, back_x, elements=None, drop_back_clip=False, same_as_body=False):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            seg = tmp / "seg"
            seg.mkdir()
            views = []
            for vid, yaw, x in (("front", 0, 70), ("back", 180, back_x)):
                img = figure(x)
                Image.fromarray(img).save(tmp / f"{vid}.png")
                body = (img != 255).any(-1) & ~((img[..., 0] > 200) & (img[..., 1] < 60))
                acc = (img[..., 0] > 200) & (img[..., 1] < 60)
                els = []
                items = (("body", "body", body), ("red clip", "accessory", acc))
                if elements:
                    items = (("skin", "body", body), ("red-clip-on-her-left", "accessory", acc))
                if same_as_body:
                    items = (("skin", "body", body), ("red-clip-on-her-left", "accessory", body))
                if drop_back_clip and vid == "back":
                    items = items[:1]
                for k, (name, typ, m) in enumerate(items):
                    f = f"{vid}_mask{k + 1:02d}.png"
                    Image.fromarray((m * 255).astype(np.uint8)).save(seg / f)
                    els.append({"name": name, "type": typ, "side": "center", "mask": f})
                (seg / f"{vid}_inventory.json").write_text(json.dumps({"elements": els}))
                views += ["--view", f"{vid}={tmp / (vid + '.png')}:{yaw}"]
            proc = subprocess.run([sys.executable, str(HERE / "inventory.py"), "gate", *views, "--segment", str(seg),
                                   "--out", str(tmp / "out"), "--min-area", "10"]
                                  + (["--elements", str(elements)] if elements else []), capture_output=True, text=True)
            return proc.returncode, json.loads(proc.stdout.strip().splitlines()[-1])

    def test_consistent_views_pass_and_mirrored_back_fails(self):
        code, report = self.run_gate(back_x=42)
        self.assertEqual((code, report["unexplained"]), (0, 0), report)
        code, report = self.run_gate(back_x=70)
        self.assertEqual(code, 1)
        self.assertTrue(any(":side:back" in p for p in report["first"]), report)

    def test_known_elements_match_by_id_and_need_a_mask_in_every_visible_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            listing = Path(tmp) / "elements.json"
            listing.write_text(json.dumps([{"name": "red clip on her left", "visible_yaws": [0, 180]}]))
            code, report = self.run_gate(back_x=42, elements=listing)
            self.assertEqual((code, report["unexplained"], report["masks"]), (0, 0, 2), report)
            two = Path(tmp) / "two.json"
            two.write_text(json.dumps([{"name": "red clip on her left", "visible_yaws": [0, 180]},
                                       {"name": "skin", "visible_yaws": [0, 180]}]))
            code, report = self.run_gate(back_x=42, elements=two, same_as_body=True)
            self.assertEqual(code, 1)
            self.assertTrue(any(":shared_mask:" in p for p in report["first"]), report)
            code, report = self.run_gate(back_x=42, elements=listing, drop_back_clip=True)
            self.assertEqual(code, 1)
            self.assertTrue(any(":missing_mask:back" in p for p in report["first"]), report)


class Planted(unittest.TestCase):
    def test_planted_case_changes_only_the_pasted_area_and_scores_a_perfect_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            img = figure(42)
            Image.fromarray(img).save(tmp / "front.png")
            acc = (img[..., 0] > 200) & (img[..., 1] < 60)
            Image.fromarray((acc * 255).astype(np.uint8)).save(tmp / "clip.png")
            inv = {"views": [{"id": "front", "image": str(tmp / "front.png"), "yaw": 0}],
                   "elements": [{"id": "clip", "type": "accessory", "name": "clip", "canonical": "red clip",
                                 "views": {"front": {"mask": str(tmp / "clip.png")}}}]}
            (tmp / "inv.json").write_text(json.dumps(inv))
            tool = str(HERE / "planted.py")
            subprocess.run([sys.executable, tool, "make", "--inventory", str(tmp / "inv.json"), "--out", str(tmp / "p"),
                            "--per-view", "2"], check=True, capture_output=True)
            cases = json.loads((tmp / "p/cases.json").read_text())["cases"]
            self.assertEqual(len(cases), 2)
            seg = tmp / "seg"
            seg.mkdir()
            for c in cases:
                planted = np.array(Image.open(c["planted"])).astype(int)
                alpha = np.array(Image.open(c["alpha"])) > 127
                changed = np.abs(planted - img).max(-1) > 0
                from scipy.ndimage import binary_dilation
                self.assertFalse((changed & ~binary_dilation(alpha, iterations=3)).any())
                self.assertFalse((alpha & acc).any())
                Image.fromarray((alpha * 255).astype(np.uint8)).save(seg / f"{c['id']}_mask01.png")
                (seg / f"{c['id']}_inventory.json").write_text(json.dumps({"elements": [{"mask": f"{c['id']}_mask01.png"}]}))
            proc = subprocess.run([sys.executable, tool, "score", "--cases", str(tmp / "p/cases.json"), "--segment", str(seg),
                                   "--out", str(tmp / "s.json")], check=True, capture_output=True, text=True)
            self.assertEqual(json.loads((tmp / "s.json").read_text())["summary"]["iou_median"], 1.0, proc.stdout)


class Regions(unittest.TestCase):
    def test_growth_stops_at_an_outline_and_at_a_colour_change(self):
        import importlib.util  # tools/artpipe has its own regions module
        spec = importlib.util.spec_from_file_location("char3d_regions", HERE / "regions.py")
        char3d_regions = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(char3d_regions)
        adjacency, grow, line_regions = char3d_regions.adjacency, char3d_regions.grow, char3d_regions.line_regions

        img = np.full((120, 120, 3), 255, np.uint8)
        img[10:110, 10:110] = (60, 170, 170)
        img[10:110, 60:62] = (20, 20, 20)
        img[40:60, 20:40] = (230, 230, 240)
        fg = (255 - img).max(-1) > 20
        lab_map, mean, area = line_regions(img, fg)
        adj = adjacency(lab_map)
        box = [10, 10, 110, 110]
        left = grow(lab_map, mean, adj, lab_map[80, 30], box, 14, area=area)
        crossed = grow(lab_map, mean, adj, lab_map[80, 30], box, 14)
        self.assertTrue(crossed[80, 90], "known-bad case: colour alone joins both halves")
        self.assertTrue(left[80, 30] and not left[80, 90], "crossed the outline")
        self.assertFalse(left[50, 30], "took the flower")
        flower = grow(lab_map, mean, adj, lab_map[50, 30], box, 14, area=area)
        self.assertTrue(flower[50, 30] and not flower[80, 30])
        self.assertLess(flower.sum(), 600)


class ElementInventoryContractTests(unittest.TestCase):
    def test_element_prefers_core_segment_over_unrelated_module(self):
        import importlib.util
        from types import ModuleType
        from unittest.mock import patch

        def load():
            spec = importlib.util.spec_from_file_location("inventory_fixture", element_masks.__file__)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        core = element_masks.segment
        unrelated = ModuleType("segment")
        with patch.dict(sys.modules, {"segment": core, "_artpipe_core_segment": unrelated}):
            self.assertIs(load().segment, core)
        with patch.dict(sys.modules, {"segment": unrelated, "_artpipe_core_segment": core}):
            self.assertIs(load().segment, core)

    def test_element_types_and_explicit_stratum_determine_the_layer(self):
        for words, declared, stratum, kind, layer in (
            ("sneakers", None, None, "element", 40),
            ("sneakers", "footwear", None, "footwear", 20),
            ("lashes", " Face ", None, "face", 10),
            ("shoe", "prop", None, "prop", 70),
            ("ribbon above the boot", "footwear", None, "footwear", 20),
            ("mieder", "garment", "back", "garment", 29),
            ("bodice", "garment", "back", "garment", 29),
            ("mantel", "garment", "front", "garment", 31),
            ("overcoat", "garment", "front", "garment", 31),
            ("p01", "accessory", None, "accessory", 60),
            ("p02", "hair", "back", "hair", 49),
            ("unknown item", " Custom ", None, "custom", 40),
            ("unknown item", None, None, "element", 40),
        ):
            with self.subTest(words=words, declared=declared, stratum=stratum):
                self.assertEqual(element_masks.infer_type(words, declared), kind)
                self.assertEqual(element_masks.base_layer(words, declared, stratum=stratum), layer)
        for label in ("undercoat", "overcoat", "上着", "p01"):
            self.assertEqual(element_masks.base_layer(label, "garment", stratum="front"), 31)
            self.assertEqual(element_masks.base_layer(label, "garment", stratum="back"), 29)
        self.assertEqual(element_masks.base_layer("p99", "garment", rank=15), 15)

    def test_element_predictor_and_staging_adapters_send_legacy_arguments(self):
        from unittest.mock import patch

        incoming = [{"image": "sample.png", "elements": [
            {"id": "bow", "name": "ribbon", "type": "accessory", "singular": False, "side": "l"},
            {"id": "hood", "desc": "back hair", "type": "garment"},
            {"id": "lace-hem", "desc": "lace hem", "type": "garment", "singular": True},
            {"id": "trim", "name": "trim on the dress", "type": "garment"},
            {"id": "eyes", "type": "face"},
        ]}]
        expected = [{"image": "sample.png", "elements": [
            {"id": "bow", "name": "ribbon", "type": "accessory", "singular": False, "side": "l", "desc": "ribbon"},
            {"id": "hood", "desc": "back hair", "type": "garment", "singular": False},
            {"id": "lace-hem", "desc": "lace hem", "type": "garment", "singular": True},
            {"id": "trim", "name": "trim on the dress", "desc": "trim on the dress", "type": "garment", "singular": False},
            {"id": "eyes", "desc": "eyes", "type": "face", "singular": False},
        ]}]
        predictor = object()
        answer = [{"fixture": 42}]
        with patch.object(element_masks.segment, "segment_batch", return_value=answer) as batch:
            self.assertEqual(element_masks.segment_elements_with_predictor(incoming, predictor=predictor), answer)
            batch.assert_called_once_with(expected, engine="sam3", threshold=.5, min_threshold=.15,
                                          legacy_format=True, carve_overlaps=False, predictor=predictor)

        with (patch.object(element_masks.segment, "segment_batch", return_value=answer) as batch,
              patch.object(element_masks, "find_sam3_weights", return_value=Path("sam3.fixture")) as weights,
              patch.object(element_masks, "find_sam3_code", return_value=Path("source")) as code):
            self.assertEqual(element_masks.run_sam3_batch(incoming, weights="weights", code_dir="checkout"), answer)
            weights.assert_called_once_with("weights")
            code.assert_called_once_with("checkout")
            batch.assert_called_once_with(expected, engine="sam3", threshold=.5, min_threshold=.15, device="auto",
                                          priority=1, sam3_weights="sam3.fixture", sam3_code="source", legacy_format=True,
                                          carve_overlaps=False, predictor=None)
        with patch.object(element_masks.segment, "select_instances", return_value=answer) as select:
            self.assertEqual(element_masks.select_instances([1, 3]), answer)
            select.assert_called_once_with([1, 3], threshold=.5, min_threshold=.15, side="center",
                                          fg=None, yaw=0., singular=False, return_soft=False)

    def test_element_view_mapping_resolves_artifacts_and_preserves_visible_yaw_limits(self):
        from unittest.mock import Mock, patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "assets" / "inputs"
            base.mkdir(parents=True)
            out = root / "output"
            (root / "parent.png").touch()
            resolved = root / "produced.png"
            doc = {"views": [
                {"name": "front", "image": "@asset", "yaw": 360},
                {"id": "side", "image": str(root / "absolute.png"), "yaw": 90},
                {"id": "back", "image": "parent.png", "yaw": 180},
                {"id": "rear-quarter", "image": "missing.png", "yaw": 225},
                {"id": "front-quarter", "image": "parent.png", "yaw": 315},
            ], "elements": [
                {"element": "Cape", "canonical": "full gown", "type": "garment", "side": "r",
                 "visible_yaws": [337.5, 180, 225],
                 "views": {"front": {"visible": True, "shows": "a long cloak"}, "back": "same as front",
                           "rear-quarter": "back cape", "front-quarter": "hidden by sleeve"}},
                {"name": "Clip", "type": "accessory",
                 "views": {"front": {"shows": "same"}, "side": {"visible": False}, "back": "absent"}},
                {"id": "vest", "visible_yaws": [23], "name": "leather vest"},
                {"id": "face"},
                {"id": "badge", "name": "ribbon", "type": "prop"},
            ]}
            paths = {"front": resolved, "side": root / "absolute.png", "back": root / "parent.png",
                     "rear-quarter": base / "missing.png", "front-quarter": root / "parent.png"}
            descriptions = {"front": ["a long cloak", "Clip", "face"], "side": ["face"],
                            "back": ["full gown", "face"], "rear-quarter": ["back cape", "Clip", "face"],
                            "front-quarter": ["Clip", "face"]}
            labels = ["front", "side, showing the character's left side", "back",
                      "back three-quarter (showing the character's right side)",
                      "front three-quarter (turned toward the viewer's left, showing the character's right side)"]
            resolver = Mock(return_value=resolved)

            def stage(batch, **kwargs):
                seg = out / "segment"
                self.assertTrue(seg.is_dir())
                self.assertEqual([row["view"] for row in batch], labels)
                self.assertEqual([row["yaw"] for row in batch], [360, 90, 180, 225, 315])
                for entry in batch:
                    name = entry["stem"]
                    self.assertEqual(entry["image"], str(paths[name]))
                    self.assertEqual(entry["out"], str(seg))
                    self.assertEqual([e["desc"] for e in entry["elements"]], [*descriptions[name], "ribbon"])
                    self.assertEqual(entry["elements"][-1]["type"], "prop")
                self.assertEqual(batch[0]["elements"][1]["id"], "Clip")
                self.assertEqual(batch[0]["elements"][0], {"id": "Cape", "type": "garment", "side": "r",
                                                          "desc": "a long cloak", "singular": False, "stratum": "none"})
                (seg / "cape.png").touch()
                (seg / "front_inventory.json").write_text(json.dumps({"elements": [
                    {"name": "Cape (rear)", "mask": "cape.png"}, {"name": "missing", "mask": "missing.png"},
                    {"name": "no mask"}, {"mask": "cape.png"},
                ]}))
                (seg / "side_inventory.json").write_text('{"elements":[]}')

            with patch.object(element_masks.segment, "segment_batch", side_effect=stage) as batch:
                mapped = element_masks.mask_inventory_views(doc, base, out, resolve=resolver, predictor=object())
                self.assertEqual(batch.call_args.kwargs["engine"], "sam3")
                self.assertEqual(batch.call_args.kwargs["sam2_variant"], "large")
                self.assertFalse(batch.call_args.kwargs["carve_overlaps"])
            result = out / "segment/cape.png"
            self.assertEqual(mapped, {"front": {"Cape": result, "cape": result}, "side": {}})
            resolver.assert_called_once_with("@asset")

    def test_element_backend_policy_routes_assets_and_rejects_unknown_backends(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for backend, carve, variant, weight in (("vlmsam", True, "small", None),
                                                     ("sam3", False, "large", "weights"),
                                                     ("grounded_sam2", False, "large", None)):
                with (self.subTest(backend=backend),
                      patch.object(element_masks.segment, "segment_batch") as batch,
                      patch.object(element_masks, "find_sam3_weights", return_value="weights") as weights,
                      patch.object(element_masks, "find_sam3_code", return_value="code") as code):
                    self.assertEqual(element_masks.mask_inventory_views({}, folder, folder, backend=backend), {})
                    batch.assert_called_once_with([], engine=backend, threshold=.5, min_threshold=.15,
                                                  device="auto", priority=1, sam3_weights=weight,
                                                  sam3_code="code" if weight else None, sam2_variant=variant,
                                                  legacy_format=True, carve_overlaps=carve, predictor=None)
                    self.assertEqual(weights.call_count, int(weight is not None))
                    self.assertEqual(code.call_count, int(weight is not None))
            with self.assertRaisesRegex(ValueError, "backend must be one of"):
                element_masks.mask_inventory_views({}, folder, folder, backend="unknown")


if __name__ == "__main__":
    unittest.main()
