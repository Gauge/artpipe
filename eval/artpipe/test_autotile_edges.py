"""Exercise custom Wang labels through the normal Artpipe step and inspect delivered atlas pixels."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import autotile
import autotile_edges
import contract
import main


def job():
    return dict(kind="autotile", id="terrain", input="base.png", transition="outer.png",
                edge_sources={"road": {"input": "road.png", "side": "S"}},
                signatures=[
                    dict(edges=dict(N="road", E="base", S="road", W="transition"), variants=3),
                    dict(edges=dict(N="base", E="transition", S="road", W="base"),
                         mask="mask.png", variants=[{}, {"input": "extra.png"}]),
                ], margin=1, spacing=2, extrude=True, columns=3, seed=333)


class NamedEdges(unittest.TestCase):
    def test_contract_and_bindings(self):
        step = job()
        for obj, field in contract.paths(step):
            obj[field] = "$" + Path(obj[field]).stem
        slots = {}
        main.validate({"steps": [step]}, slots=slots)
        self.assertEqual(set(slots), {"base", "road", "outer", "extra", "mask"})
        self.assertEqual(main.steer.resources([step]), ["cpu"])
        for bad in ({"mode": "edge16"}, {"corner_rule": "square"}, {"tile_size": [4, 10]},
                    {"signatures": []}, {"signatures": [{}]}, {"edge_sources": {}},
                    {"edge_sources": {"road": {"input": "a", "side": "X"}}}):
            with self.assertRaises(ValueError):
                autotile.validate({**step, **bad})
        for bad in (True, 0, -4, [], [{"color": "red"}], ["a"], [{"mask": False}]):
            step["signatures"][0]["variants"] = bad
            with self.assertRaises(ValueError):
                autotile.validate(step)

    def test_registered_variants_and_actual_pair_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for w, h, feather in [(19, 15, "hard"), (18, 18, "smooth"), (11, 13, "linear")]:
                with self.subTest(size=(w, h), feather=feather):
                    images = {}
                    for seed, name in enumerate(["base", "road", "outer", "extra"]):
                        rgba = np.random.default_rng(seed).integers(0, 256, (h, w, 4), dtype=np.uint8)
                        rgba[h//2, w//2, 3] = 255
                        Image.fromarray(rgba).save(root / f"{name}.png")
                        images[name] = rgba
                    mask = Image.new("L", (w, h), 255)
                    mask.putpixel((w//2 - 1, h//2), 0)
                    mask.save(root / "mask.png")
                    step = dict(job(), feather=feather)
                    result = autotile.autotile(step, root, root.joinpath, None)
                    sheet = Image.open(result).convert("RGBA")
                    meta = json.loads((root / "autotile.json").read_text())
                    entries = meta["tiles"]
                    self.assertEqual((meta["tile_count"], meta["mode"]), (5, "custom"))
                    self.assertTrue(meta["corner_overrides"])
                    self.assertFalse((root / "tileset.tsj").exists())
                    full, half = [], []
                    for tile in entries:
                        self.assertEqual(set(tile["edges"]), set("NESW"))
                        x, y = tile["rect"]["x"], tile["rect"]["y"]
                        crop = sheet.crop((x, y, x+w, y+h))
                        full.append(np.asarray(crop))
                        half.append(np.asarray(crop.resize(((w+1)//2, (h+1)//2), Image.Resampling.BOX)))
                    np.testing.assert_array_equal(full[0][0, 2:-2], images["road"][-1, 2:-2])
                    np.testing.assert_array_equal(full[-1][h//2, w//2], images["extra"][h//2, w//2])
                    np.testing.assert_array_equal(full[-1][h//2, w//2-1], images["outer"][h//2, w//2-1])
                    self.assertEqual(len({tile.tobytes() for tile in full}), len(entries))
                    legal = 0
                    for i, a in enumerate(entries):
                        for j, b in enumerate(entries):
                            if a["edges"]["E"] == b["edges"]["W"]:
                                legal += 1
                                for scale in (full, half):
                                    np.testing.assert_array_equal(scale[i][:, -1], scale[j][:, 0])
                            if a["edges"]["S"] == b["edges"]["N"]:
                                legal += 1
                                for scale in (full, half):
                                    np.testing.assert_array_equal(scale[i][-1], scale[j][0])
                    self.assertEqual(legal, meta["edge_checks"]["legal_pairs"])
                    self.assertEqual(legal, sum(g["exact_both"] for g in meta["edge_checks"]["groups"]))
                    again = autotile.autotile(step, root, root.joinpath, None)
                    with Image.open(again) as im:
                        self.assertEqual(sheet.tobytes(), im.tobytes())

    def test_detects_full_or_reduced_only_defects(self):
        entries = [dict(edges=dict.fromkeys("NESW", "base"), rect=dict(x=0, y=0, w=10, h=8))]
        for index, scale in [(0, "full"), (1, "half")]:
            sheet = Image.new("RGBA", (10, 8), "red")
            sheet.putpixel((index, 3), (0, 0, 0, 0))
            with self.assertRaisesRegex(ValueError, scale + " edge mismatch"):
                autotile_edges.check_pairs(sheet, entries, sheet.size)
