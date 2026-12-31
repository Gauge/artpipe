"""Name-invariance test across every layer-line tool that takes rows.

The same layers with the same explicit fields — once with English names, once
with opaque IDs ('p01'...), and once with non-English / Unicode names — must
produce the exact same tree, order, axes, checks, and pixels.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import item_materials  # noqa: E402
import layer_check  # noqa: E402
import layer_own  # noqa: E402
import layer_splitter  # noqa: E402
import layer_tree  # noqa: E402
import layerset  # noqa: E402
import part_axis  # noqa: E402
import part_held  # noqa: E402
import part_own  # noqa: E402
import part_short  # noqa: E402
import segment  # noqa: E402


def _rect(h, w, x0, y0, x1, y1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def _disk(h, w, cx, cy, r):
    yy, xx = np.mgrid[:h, :w]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2


class LayerLineNameInvarianceTests(unittest.TestCase):
    """Run every row-taking layer-line tool under English, 'p01…', and non-English names."""

    def test_part_own_tree_order_joints_and_pixels_are_name_invariant(self):
        h, w = 140, 140
        rgb = np.full((h, w, 3), 235, dtype=np.uint8)
        body = _rect(h, w, 50, 50, 90, 110)
        head = _rect(h, w, 56, 20, 84, 52)
        ear = _rect(h, w, 54, 10, 66, 22)
        hair = _rect(h, w, 52, 16, 88, 66) & ~_rect(h, w, 60, 26, 80, 48)
        arm = _rect(h, w, 24, 54, 52, 70)
        hand = _rect(h, w, 12, 54, 26, 70)
        fig = body | head | ear | hair | arm | hand
        rgb[body] = (70, 95, 160)
        rgb[head] = (230, 195, 165)
        rgb[ear] = (225, 185, 155)
        rgb[hair] = (90, 50, 30)
        rgb[arm] = (70, 95, 160)
        rgb[hand] = (230, 195, 165)
        depth = np.full((h, w), 0.5, dtype=np.float32)
        depth[hair & _rect(h, w, 52, 16, 88, 52)] = 0.7
        depth[hair & _rect(h, w, 52, 52, 88, 66)] = 0.3

        schemes = [
            {"fig": "hero", "head": "head", "ear": "ear", "hair": "hair", "arm": "arm_l", "hand": "hand_l"},
            {"fig": "p00", "head": "p01", "ear": "p02", "hair": "p03", "arm": "p04", "hand": "p05"},
            {"fig": "人物", "head": "kopf", "ear": "ohr", "hair": "髪", "arm": "arm_links", "hand": "рука"},
        ]
        snapshots = []
        for s in schemes:
            inv = {v: k for k, v in s.items()}
            inv[f"{s['fig']}_body"] = "body"
            inv[f"{s['hair']}_front"] = "hair_front"
            inv[f"{s['hair']}_back"] = "hair_back"
            parts = [
                {"name": s["head"], "part": "head", "mask": head},
                {"name": s["ear"], "part": "ear", "parent": s["head"], "mask": ear},
                {"name": s["hair"], "part": "hair", "parent": s["head"], "strands": True, "mask": hair},
                {"name": s["arm"], "part": "arm", "mask": arm},
                {"name": s["hand"], "part": "hand", "parent": s["arm"], "mask": hand},
            ]
            rows, rep = part_own.own_parts(rgb, fig, parts, name=s["fig"], depth=depth)
            snap = []
            for r in rows:
                snap.append((
                    inv[r["name"]],
                    inv.get(r["parent"]),
                    r["stratum"],
                    r["area"],
                    r["box"],
                    r["joint"],
                    sorted(inv[m] for m in r["moves"]),
                    r["mask"].tobytes(),
                ))
            snapshots.append((snap, rep["claimed_px"], rep["figure_px"], rep["strand_px"]))
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(snapshots[0], snapshots[2])

    def test_part_short_and_part_held_are_name_invariant(self):
        h, w = 160, 120
        rgb = np.full((h, w, 3), 240, dtype=np.uint8)
        body = _rect(h, w, 36, 30, 84, 108)
        leg = _rect(h, w, 40, 108, 56, 148)
        arm = _rect(h, w, 14, 38, 36, 56)
        trousers = _rect(h, w, 40, 74, 56, 112)
        mug = _rect(h, w, 4, 40, 16, 56)
        rgb[body] = (50, 70, 130)
        rgb[trousers] = (40, 55, 110)
        rgb[leg] = (40, 55, 110)
        rgb[arm] = (220, 185, 155)
        rgb[mug] = (180, 50, 40)
        pts = {
            "l_hip": (48.0, 78.0, 0.9), "l_knee": (48.0, 108.0, 0.9), "l_ankle": (48.0, 140.0, 0.9),
            "l_shoulder": (34.0, 46.0, 0.9), "l_elbow": (24.0, 46.0, 0.9), "l_wrist": (16.0, 46.0, 0.9),
        }
        schemes = [
            {"body": "fig_body", "leg": "leg_l", "arm": "arm_l"},
            {"body": "p00", "leg": "p01", "arm": "p02"},
            {"body": "体", "leg": "bein_links", "arm": "рука_л"},
        ]
        short_snaps, held_snaps = [], []
        for s in schemes:
            inv = {v: k for k, v in s.items()}
            rows = [
                {"name": s["body"], "role": "body", "mask": body.copy(), "parent": None, "joint": None, "moves": [s["leg"], s["arm"]]},
                {"name": s["leg"], "role": "part", "part": "leg", "mask": leg.copy(), "parent": s["body"], "joint": None, "moves": []},
                {"name": s["arm"], "role": "part", "part": "arm", "mask": arm.copy(), "parent": s["body"], "joint": None, "moves": []},
            ]
            short_list = part_short.short(rows, pts)
            repaired, facts, _ = part_short.repair(rgb, rows, {"trousers": [(0.9, trousers)]}, short_list)
            short_snaps.append((
                [(inv[x["row"]], x["word"], x["side"], round(x["from"], 3)) for x in short_list],
                {inv[k]: v for k, v in facts.items()},
                [(inv[r["name"]], r["mask"].tobytes(), r["joint"]) for r in repaired],
            ))
            things, findings = part_held.pick(rgb, {"hand": [(0.9, _rect(h, w, 12, 40, 20, 54))],
                                                    "tool": [(0.9, mug)]}, rows, pts)
            added = part_held.add(rows, things, rgb=rgb)
            held_snaps.append((
                len(things),
                findings,
                [(inv.get(r["name"], r["name"]), inv.get(r["parent"], r["parent"]), r["mask"].tobytes(), r["joint"])
                 for r in added],
            ))
        self.assertEqual(short_snaps[0], short_snaps[1])
        self.assertEqual(short_snaps[0], short_snaps[2])
        self.assertEqual(held_snaps[0], held_snaps[1])
        self.assertEqual(held_snaps[0], held_snaps[2])

    def test_part_axis_and_layer_tree_are_name_invariant(self):
        h, w = 160, 160
        rgb = np.full((h, w, 3), 230, dtype=np.uint8)
        bg = np.ones((h, w), bool)
        wheel_m = _disk(h, w, 80, 80, 42) & ~_disk(h, w, 80, 80, 12)
        hub_m = _disk(h, w, 80, 80, 12)
        rgb[wheel_m] = (90, 60, 35)
        rgb[hub_m] = (140, 100, 55)

        def rgba_of(mask):
            out = np.zeros((h, w, 4), np.uint8)
            out[mask, :3] = rgb[mask]
            out[mask, 3] = 255
            return out

        schemes = [
            {"bg": "wall", "wheel": "cart_wheel", "hub": "wheel_hub"},
            {"bg": "p00", "wheel": "p01", "hub": "p02"},
            {"bg": "壁", "wheel": "車輪", "hub": "ハブ"},
        ]
        snaps = []
        for s in schemes:
            inv = {v: k for k, v in s.items()}
            rows = [
                {"name": s["bg"], "role": "scene", "rgba": rgba_of(bg), "mask": bg},
                {"name": s["wheel"], "role": "object", "part": "wheel", "hub": s["hub"],
                 "rgba": rgba_of(wheel_m), "mask": wheel_m},
                {"name": s["hub"], "role": "object", "part": "hub", "parent": s["wheel"],
                 "rgba": rgba_of(hub_m), "mask": hub_m},
            ]
            tree_in = {
                "schema": "artpipe.parttree/1", "width": w, "height": h,
                "parts": [
                    {"name": s["bg"], "role": "scene", "parent": None},
                    {"name": s["wheel"], "role": "object", "part": "wheel", "hub": s["hub"], "parent": None,
                     "motion": {"kind": "turn"}},
                    {"name": s["hub"], "role": "object", "part": "hub", "parent": s["wheel"]},
                ],
            }
            got_tree = part_axis.measure(rgb, rows, tree_in, s["wheel"])
            probs = layer_tree.problems(got_tree)
            w_row = next(p for p in got_tree["parts"] if p["name"] == s["wheel"])
            self.assertIsNotNone(w_row.get("joint"))
            snaps.append((w_row.get("joint"), w_row.get("motion"), probs))
        self.assertEqual(snaps[0], snaps[1])
        self.assertEqual(snaps[0], snaps[2])

    def test_layer_own_and_layer_check_are_name_invariant(self):
        h, w = 128, 128
        rgb = np.full((h, w, 3), (40, 120, 200), dtype=np.uint8)
        m1 = _rect(h, w, 16, 24, 68, 100)
        m2 = _rect(h, w, 54, 34, 112, 96)
        rgb[m1] = (200, 60, 50)
        rgb[m2] = (50, 180, 80)
        depth = np.full((h, w), 0.2, dtype=np.float32)
        depth[m1] = 0.6
        depth[m2] = 0.9

        schemes = [
            {"a": "red_box", "b": "green_box", "bg": "sky"},
            {"a": "p01", "b": "p02", "bg": "p00"},
            {"a": "箱_赤", "b": "grüne_kiste", "bg": "небо"},
        ]
        snaps = []
        for s in schemes:
            finds = [
                {"word": s["a"], "name": s["a"], "source": "caller", "score": 0.9, "mask": m1.astype(np.float32)},
                {"word": s["b"], "name": s["b"], "source": "caller", "score": 0.9, "mask": m2.astype(np.float32)},
                {"word": s["bg"], "name": s["bg"], "source": "caller", "score": 0.8, "mask": np.ones((h, w), np.float32)},
            ]
            rows, _owner, _rep = layer_own.settle(rgb, finds, depth)
            inv = {layer_own.named(v): k for k, v in s.items()}
            own_snap = [(inv.get(r["name"], r["name"]), r["area"], r["box"], r["mask"].tobytes()) for r in rows]

            ls = layerset.LayerSet(w, h)
            for r in rows:
                rgba = np.zeros((h, w, 4), np.uint8)
                rgba[r["mask"], :3] = rgb[r["mask"]]
                rgba[r["mask"], 3] = 255
                ls.add(r["name"], rgba, role=r.get("role", "object"))
            import layer_move
            stack = layer_move.Stack(ls, None, rgb)
            nums = layer_check.numbers(stack)
            det = layer_check.look(rgb, ls, details=True)
            norm_nums = sorted((r["check"], inv.get(r["name"], r["name"]), tuple(r["at"] or ()), r["value"], r["limit"])
                               for r in nums)
            norm_probs = sorted((p["check"], inv.get(p["name"], p["name"]), tuple(p["at"] or ()), p["value"], p["limit"])
                                for p in det["findings"])
            snaps.append((own_snap, norm_nums, norm_probs))
        self.assertEqual(snaps[0], snaps[1])
        self.assertEqual(snaps[0], snaps[2])

    def test_layer_splitter_fit_segment_order_and_item_materials_are_name_invariant(self):
        h, w = 80, 80
        src = np.full((h, w, 3), (30, 90, 170), dtype=np.uint8)
        front_m = _rect(h, w, 24, 20, 56, 60)
        back_m = _rect(h, w, 10, 10, 70, 70)
        src[back_m] = (180, 120, 60)
        src[front_m] = (210, 40, 40)

        def rgba_of(mask, colour):
            out = np.zeros((h, w, 4), np.uint8)
            out[mask, :3] = colour
            out[mask, 3] = 255
            return out

        schemes = [
            {"bg": "sky", "back": "wall_back", "front": "door_front"},
            {"bg": "p00", "back": "p01", "front": "p02"},
            {"bg": "空", "back": "wand", "front": "дверь"},
        ]
        split_snaps, order_snaps, mat_snaps = [], [], []
        for s in schemes:
            inv = {v: k for k, v in s.items()}
            model_layers = [
                rgba_of(np.ones((h, w), bool), (30, 90, 170)),
                rgba_of(back_m, (180, 120, 60)),
                rgba_of(front_m, (210, 40, 40)),
            ]
            names = [s["bg"], s["back"], s["front"]]
            meta = {
                s["bg"]: {"role": "background"},
                s["back"]: {"role": "object", "part": "body"},
                s["front"]: {"role": "object", "part": "limb"},
            }
            fitted = layer_splitter.fit_to_source(src, model_layers, names, parts_meta=meta)
            split_snaps.append([
                (inv.get(la["name"], la["name"]), la["rgba"].tobytes(), la.get("source_match"), la.get("duplicate"))
                for la in fitted
            ])

            seg_items = [
                ({"id": s["back"], "name": s["back"], "stratum": "back", "box": [10, 10, 70, 70], "area": int(back_m.sum())}, back_m),
                ({"id": s["front"], "name": s["front"], "stratum": "front", "box": [24, 20, 56, 60], "area": int(front_m.sum())}, front_m),
            ]
            order_map, _edges = segment.infer_layer_order(seg_items, rgb=src)
            order_snaps.append({inv[k]: v for k, v in order_map.items()})

            pal_back = item_materials.palette({"id": s["back"], "name": s["back"], "materials": ["cloth"]})
            pal_front = item_materials.palette({"id": s["front"], "name": s["front"], "materials": ["metal"]})
            mat_snaps.append((pal_back, pal_front))

        self.assertEqual(split_snaps[0], split_snaps[1])
        self.assertEqual(split_snaps[0], split_snaps[2])
        self.assertEqual(order_snaps[0], order_snaps[1])
        self.assertEqual(order_snaps[0], order_snaps[2])
        self.assertEqual(mat_snaps[0], mat_snaps[1])
        self.assertEqual(mat_snaps[0], mat_snaps[2])


if __name__ == "__main__":
    unittest.main()
