"""Unit tests for kept-round finding keys, concurrent store safety, half-written recovery, and hardlink reuse."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))

import layer_discover
import layer_saves
import layer_signs
import layer_steps
import layer_tree


class TestLayerSavesMends(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.h, self.w = 96, 120
        bg = np.full((self.h, self.w, 3), (210, 205, 195), np.uint8)
        y, x = np.mgrid[:self.h, :self.w]
        self.m1 = (x - 36) ** 2 + (y - 48) ** 2 < 16 ** 2
        self.m2 = (x - 84) ** 2 + (y - 48) ** 2 < 16 ** 2
        pic = bg.copy()
        pic[self.m2] = (50, 120, 200)
        pic[self.m1] = (200, 60, 50)
        self.src = self.root / "src.png"
        Image.fromarray(pic).save(self.src)
        self.prop = self.root / "prop"
        self.prop.mkdir()
        rows = [
            {"name": "wall", "word": "wall", "role": "scene", "mask": (~(self.m1 | self.m2)).astype(np.float32)},
            {"name": "red", "word": "red ball", "role": "object", "mask": self.m1.astype(np.float32)},
            {"name": "blue", "word": "blue ball", "role": "object", "mask": self.m2.astype(np.float32)},
        ]
        tree = {
            "schema": layer_tree.SCHEMA,
            "width": self.w,
            "height": self.h,
            "signs": {"version": 1, "staying": {}},
            "parts": [
                {"name": "wall", "word": "wall", "role": "scene", "parent": None, "over": []},
                {"name": "red", "word": "red ball", "role": "object", "parent": None, "over": ["wall"]},
                {"name": "blue", "word": "blue ball", "role": "object", "parent": None, "over": ["wall", "red"]},
            ],
            "orders": [{"front": "red", "behind": "blue"}],
        }
        layer_discover.save_elements(rows, self.prop, size=(self.w, self.h))
        layer_tree.save(tree, self.prop)

    def tearDown(self):
        self.td.cleanup()

    def _run_cpu(self, step, dest):
        dest.mkdir(parents=True, exist_ok=True)
        with patch("layer_depth.estimate", side_effect=FileNotFoundError("no depth")), \
             patch.object(layer_signs, "settle_rows", return_value=None):
            return layer_steps.run_rounds(step, dest, lambda p: Path(p), render=None)

    def test_relative_seam_mask_change_invalidates_kept_round(self):
        seam_file = self.root / "seam_rel.png"
        Image.fromarray(np.zeros((self.h, self.w), np.uint8)).save(seam_file)
        prev_cwd = os.getcwd()
        os.chdir(self.root)
        try:
            r1 = self.root / "r1"
            self._run_cpu(
                {"kind": "layerise", "input": str(self.src), "tree": str(self.prop / "tree.json"),
                 "fill": "cpu", "look": False, "depth": False, "formats": [], "seed": 17, "seam": "seam_rel.png"},
                r1,
            )
            # Modify the relative seam mask file in place.
            Image.fromarray(np.full((self.h, self.w), 255, np.uint8)).save(seam_file)
            r2 = self.root / "r2"
            self._run_cpu(
                {"kind": "layerise", "input": str(self.src), "resume": str(r1 / "steps/rounds/00.json"),
                 "fill": "cpu", "look": False, "depth": False, "formats": [], "seed": 17, "seam": "seam_rel.png"},
                r2,
            )
            rep = json.loads((r2 / "report.json").read_text(encoding="utf-8"))
            self.assertIsNone(rep.get("kept_rounds"))
        finally:
            os.chdir(prev_cwd)

    def test_bind_findings_tracks_imported_checks_cuda_env_and_workflows(self):
        eff = {"fill": "cpu", "depth": False, "look": False}
        tools = Path(layer_saves.__file__).resolve().parent
        repo_root = tools.parents[1]

        # 1. Imported module discovery includes checks/colour.py without a hand-written list.
        hashes = layer_saves._imported_code_hashes(repo_root, tools, (tools / "layer_steps.py", tools / "layer_saves.py"))
        self.assertIn("tools/artpipe/checks/colour.py", hashes)
        orig_content = layer_saves.content

        def tweaked_colour(p):
            if Path(p).resolve().as_posix().endswith("tools/artpipe/checks/colour.py"):
                return "deadbeef" * 4
            return orig_content(p)

        s1, s2 = layer_saves.Saves(self.root / "c1"), layer_saves.Saves(self.root / "c2")
        s1.bind_findings(self.src, seed=17, settings=eff, engine="feynobg")
        with patch.object(layer_saves, "content", side_effect=tweaked_colour):
            s2.bind_findings(self.src, seed=17, settings=eff, engine="feynobg")
        self.assertNotEqual(s1.findings, s2.findings)

        # 2. CUDA_VISIBLE_DEVICES alters findings key.
        sg, sc = layer_saves.Saves(self.root / "g1"), layer_saves.Saves(self.root / "g2")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            sg.bind_findings(self.src, seed=17, settings=eff, engine="feynobg")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            sc.bind_findings(self.src, seed=17, settings=eff, engine="feynobg")
        self.assertNotEqual(sg.findings, sc.findings)

        # 3. Workflow JSON graph change alters findings key.
        wf_files = sorted((repo_root / "workflows" / "artpipe").rglob("*.json"))
        comfy_wf = next(p for p in wf_files if p.name not in ("weights.lock.json", "sdxl.lock.json", "model-terms.lock.json"))

        def tweaked_wf(p):
            if Path(p).resolve() == comfy_wf.resolve():
                return "cafebabe" * 4
            return orig_content(p)

        w1, w2 = layer_saves.Saves(self.root / "w1"), layer_saves.Saves(self.root / "w2")
        w1.bind_findings(self.src, seed=17, settings=eff, engine="feynobg")
        with patch.object(layer_saves, "content", side_effect=tweaked_wf):
            w2.bind_findings(self.src, seed=17, settings=eff, engine="feynobg")
        self.assertNotEqual(w1.findings, w2.findings)

    def test_concurrent_store_writes_are_race_free(self):
        shared = self.root / "shared"
        eff = {"fill": "cpu", "depth": False, "look": False}
        sa, sb = layer_saves.Saves(shared), layer_saves.Saves(shared)
        sa.bind_findings(self.src, seed=17, settings=eff, engine="feynobg")
        sb.bind_findings(self.src, seed=17, settings=eff, engine="feynobg")
        errors = []

        def run_both(fn):
            t1 = threading.Thread(target=fn, args=(sa, 1))
            t2 = threading.Thread(target=fn, args=(sb, 2))
            t1.start(); t2.start(); t1.join(); t2.join()

        def w_remember(sv, idx):
            for k in range(30):
                try:
                    sv.remember(f"k_{k}", {"arr": np.full((32, 32), idx, np.uint8), "v": k})
                except Exception as exc:
                    errors.append(("remember", exc))

        def w_pack(sv, idx):
            for k in range(30):
                arr = np.full((64, 64), k, np.uint8)
                try:
                    sv._pack(arr)
                    got = sv._unpack({"$array": layer_saves.array_id(arr)})
                    assert got.shape == (64, 64)
                except Exception as exc:
                    errors.append(("pack", exc))

        img = np.full((48, 48, 3), 120, np.uint8)

        def w_choice(sv, idx):
            fn = sv.choice(1)
            for k in range(20):
                try:
                    fn("red", f"whole_{k}", img + (k % 5))
                except Exception as exc:
                    errors.append(("choice", exc))

        run_both(w_remember)
        run_both(w_pack)
        run_both(w_choice)
        self.assertEqual(errors, [])

    def test_half_written_store_files_are_treated_as_missing_and_rebuilt(self):
        store = self.root / "broken"
        sv = layer_saves.Saves(store)
        sv.bind_findings(self.src, seed=17, settings={"fill": "cpu"}, engine="feynobg")

        # 1. Truncated .npz in arrays/
        arr = np.ones((24, 24), np.uint8) * 9
        sv.remember("arrkey", {"mask": arr})
        aid = layer_saves.array_id(arr)
        npz = store / "arrays" / f"{aid}.npz"
        npz.write_bytes(b"PK\x03\x04truncated")
        self.assertEqual(sv.recalled("arrkey"), (False, None))
        self.assertFalse(npz.exists())
        sv.remember("arrkey", {"mask": arr})
        hit, val = sv.recalled("arrkey")
        self.assertTrue(hit)
        np.testing.assert_array_equal(val["mask"], arr)

        # 2. Existing findings/<key> with missing or truncated files/choice.png
        pic = np.full((32, 32, 3), 88, np.uint8)
        ckey = sv.finding_key("choice-picture", layer_saves.array_id(pic))
        (store / "findings" / ckey).mkdir(parents=True, exist_ok=True)
        (store / "findings" / ckey / "result.json").write_text("true", encoding="utf-8")
        rel = sv.choice(1)("red", "whole_1", pic)
        self.assertTrue(layer_saves._valid_png(store / "choice" / Path(rel).name))
        # Now truncate findings/<key>/files/choice.png and call choice() again:
        (store / "findings" / ckey / "files" / "choice.png").write_bytes(b"\x89PNG\r\n\x1a\ntrunc")
        sv.choice(1)("red", "whole_2", pic)
        self.assertTrue(layer_saves._valid_png(store / "choice" / "01_red_whole_2.png"))

        # 3. Missing files/ when folder is requested -> miss, and remember() rebuilds it
        (store / "findings" / "nofiles").mkdir(parents=True, exist_ok=True)
        (store / "findings" / "nofiles" / "result.json").write_text("[]", encoding="utf-8")
        out_f = self.root / "recalled_out"
        self.assertEqual(sv.recalled("nofiles", out_f), (False, None))
        src_f = self.root / "fresh_files"
        src_f.mkdir()
        (src_f / "parts.json").write_text("{}", encoding="utf-8")
        sv.remember("nofiles", [], src_f)
        self.assertEqual(sv.recalled("nofiles", out_f), (True, []))
        self.assertTrue((out_f / "parts.json").is_file())

        # 4. Leftover .part files are NOT linked into a resumed store
        (store / "arrays" / "orphan.part").write_bytes(b"half")
        sv.save(0, {"ok": True}, {"rounds": 1})
        resumed = self.root / "resumed"
        layer_saves.Saves(resumed, store / "00.json")
        self.assertFalse((resumed / "arrays" / "orphan.part").exists())

    def test_resume_hardlinks_findings_and_falls_back_to_copy(self):
        store = self.root / "link_store"
        sv = layer_saves.Saves(store)
        sv.bind_findings(self.src, seed=17, settings={"fill": "cpu"}, engine="feynobg")
        big = np.full((128, 128, 3), 77, np.uint8)
        fdir = self.root / "look_src"
        fdir.mkdir()
        Image.fromarray(big).save(fdir / "picture.png")
        sv.remember("sam3_pic", [{"word": "x"}], fdir)
        sv.choice(1)("red", "whole_1", big)

        # Hardlink check: choice/ and recalled look/ share inode with findings/
        c_src = store / "findings" / sv.finding_key("choice-picture", layer_saves.array_id(big)) / "files" / "choice.png"
        c_dst = store / "choice" / "01_red_whole_1.png"
        self.assertTrue(layer_saves._same_inode(c_src, c_dst))

        look_dst = self.root / "look_recalled"
        hit, _ = sv.recalled("sam3_pic", look_dst)
        self.assertTrue(hit)
        self.assertTrue(layer_saves._same_inode(store / "findings" / "sam3_pic" / "files" / "picture.png", look_dst / "picture.png"))

        # Copy fallback when os.link raises OSError (e.g. EXDEV across filesystems)
        fallback_dst = self.root / "look_copy"
        with patch("os.link", side_effect=OSError("cross-device link")):
            hit2, _ = sv.recalled("sam3_pic", fallback_dst)
        self.assertTrue(hit2)
        self.assertTrue((fallback_dst / "picture.png").is_file())
        self.assertFalse(layer_saves._same_inode(store / "findings" / "sam3_pic" / "files" / "picture.png", fallback_dst / "picture.png"))
        self.assertEqual((fallback_dst / "picture.png").read_bytes(), (look_dst / "picture.png").read_bytes())

    def test_recomputed_finding_with_different_value_replaces_old_index(self):
        store = self.root / "reindex"
        sv = layer_saves.Saves(store)
        sv.findings = "k"
        old_arr = np.full((4, 5), 5, np.uint8)
        new_arr = np.full((4, 5), 6, np.uint8)
        sv.remember("obs", old_arr)
        old_id = sv._pack(old_arr)["$array"]
        (store / "arrays" / f"{old_id}.npz").write_bytes(b"truncated")
        self.assertEqual(sv.recalled("obs"), (False, None))
        sv.remember("obs", new_arr)
        hit, got = sv.recalled("obs")
        self.assertTrue(hit)
        np.testing.assert_array_equal(got, new_arr)

    def test_truncated_array_in_adopted_round_falls_back_without_aborting(self):
        # End-to-end through run_rounds: corrupt an array in completed round 01, resume 00 -> falls back & recomputes
        r1 = self.root / "r1_whole"
        self._run_cpu(
            {"kind": "layerise", "input": str(self.src), "tree": str(self.prop / "tree.json"),
             "fill": "cpu", "look": False, "depth": False, "formats": [], "seed": 17},
            r1,
        )
        d00 = json.loads((r1 / "steps/rounds/00.json").read_text(encoding="utf-8"))
        d01 = json.loads((r1 / "steps/rounds/01.json").read_text(encoding="utf-8"))

        def array_ids(obj):
            if isinstance(obj, list):
                return [x for v in obj for x in array_ids(v)]
            if isinstance(obj, dict):
                if "$array" in obj:
                    return [obj["$array"]]
                return [x for v in obj.values() for x in array_ids(v)]
            return []

        only_01 = sorted(set(array_ids(d01["state"])) - set(array_ids(d00["state"])))
        self.assertTrue(only_01)
        (r1 / "steps/rounds/arrays" / f"{only_01[0]}.npz").write_bytes(b"half")

        # 1) Resuming 00.json skips adopting corrupt 01.json, notes it, and finishes round 1 cleanly
        r2 = self.root / "r2_fallback"
        self._run_cpu(
            {"kind": "layerise", "input": str(self.src), "resume": str(r1 / "steps/rounds/00.json"),
             "fill": "cpu", "look": False, "depth": False, "formats": [], "seed": 17},
            r2,
        )
        rep2 = json.loads((r2 / "report.json").read_text(encoding="utf-8"))
        self.assertIsNone(rep2.get("kept_rounds"))
        self.assertTrue(any("damaged array" in w for w in rep2.get("warnings") or ()), rep2.get("warnings"))
        self.assertTrue((r2 / "layerset.json").is_file())

        # 2) Directly resuming corrupt 01.json falls back to 00.json, notes it, and finishes cleanly
        r3 = self.root / "r3_direct_fallback"
        self._run_cpu(
            {"kind": "layerise", "input": str(self.src), "resume": str(r1 / "steps/rounds/01.json"),
             "fill": "cpu", "look": False, "depth": False, "formats": [], "seed": 17},
            r3,
        )
        rep3 = json.loads((r3 / "report.json").read_text(encoding="utf-8"))
        self.assertTrue(any("fell back to round 00" in w for w in rep3.get("warnings") or ()), rep3.get("warnings"))
        self.assertTrue((r3 / "layerset.json").is_file())

    def test_resume_and_stage_reruns_never_modify_older_run_or_store(self):
        # Run 1: full round + lifted/moved sheets + finder stage
        r1 = self.root / "orig_run"
        self._run_cpu(
            {"kind": "layerise", "input": str(self.src), "tree": str(self.prop / "tree.json"),
             "fill": "cpu", "look": False, "depth": False, "formats": [], "seed": 17},
            r1,
        )
        # Also populate looks/ (lifted + moved) and finder findings in r1
        import layerset
        ls = layerset.load(r1 / "layerset.json")
        looks1 = r1 / "steps/rounds/looks"
        layer_steps.lifted_sheet([(n, ls.get(n).rgba) for n in ("red", "blue") if n in ls.names()], looks1, r1, 1)
        layer_steps.moved_sheets(ls, ls.tree, ["red", "blue"], looks1, r1, 1)
        eyes_store = layer_saves.Saves(r1 / "steps/rounds")
        eyes_store.findings = "f"
        eyes_dir = r1 / "steps/look"
        with patch("layer_discover.look_for_all", return_value=[[]]):
            layer_steps._Eyes(eyes_dir, saves=eyes_store).things([np.full((16, 16, 3), 30, np.uint8)], ["red"])

        # Snapshot bytes and mtime_ns of EVERY file in the older run and its store
        snap = {
            p.relative_to(r1).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in r1.rglob("*") if p.is_file()
        }

        # Resume in a new run, rerun stages (adopted resume, non-adopted rerun, report sheets, finder restart)
        r2 = self.root / "resumed_adopt"
        self._run_cpu(
            {"kind": "layerise", "input": str(self.src), "resume": str(r1 / "steps/rounds/00.json"),
             "fill": "cpu", "look": False, "depth": False, "formats": [], "seed": 17},
            r2,
        )
        # Adopted run keeps steps/rounds.txt matching original
        self.assertTrue((r2 / "steps/rounds.txt").is_file())
        self.assertEqual((r2 / "steps/rounds.txt").read_text(encoding="utf-8"),
                         (r1 / "steps/rounds.txt").read_text(encoding="utf-8"))

        # Rewrite lifted + moved sheets in r2 with altered pixels
        ls2 = layerset.load(r2 / "layerset.json")
        alt_rgba = ls2.get("red").rgba.copy()
        alt_rgba[..., :3] ^= 0x55
        layer_steps.lifted_sheet([("red", alt_rgba)], r2 / "steps/rounds/looks", r2, 1)
        layer_steps.moved_sheets(ls2, ls2.tree, ["red"], r2 / "steps/rounds/looks", r2, 1)

        # Restart finder in the same working folder with a different picture
        with patch("layer_discover.look_for_all", return_value=[[]]):
            layer_steps._Eyes(r2 / "steps/look", saves=layer_saves.Saves(r2 / "steps/rounds")).things(
                [np.full((16, 16, 3), 180, np.uint8)], ["red"]
            )
        # Also restart finder directly in r1's working dir with another picture -> stored finding must stay intact
        stored_pic = next((r1 / "steps/rounds/findings").glob("*/files/picture.png"))
        stored_before = (stored_pic.read_bytes(), stored_pic.stat().st_mtime_ns)
        with patch("layer_discover.look_for_all", return_value=[[]]):
            layer_steps._Eyes(eyes_dir, saves=eyes_store).things([np.full((16, 16, 3), 210, np.uint8)], ["red"])
        self.assertEqual((stored_pic.read_bytes(), stored_pic.stat().st_mtime_ns), stored_before)

        # Every file in r1 (outside eyes_dir which we intentionally restarted directly above) must be untouched in bytes AND mtime
        for rel, (old_bytes, old_mtime) in snap.items():
            if rel.startswith("steps/look/"):
                continue
            p = r1 / rel
            self.assertTrue(p.is_file(), f"missing {rel}")
            self.assertEqual(p.read_bytes(), old_bytes, f"bytes changed in older run: {rel}")
            self.assertEqual(p.stat().st_mtime_ns, old_mtime, f"mtime changed in older run: {rel}")

    def test_restarted_stage_unlinks_linked_files_before_plain_writer(self):
        old_run = self.root / "old_stage_run"
        old = layer_saves.Saves(old_run / "steps/rounds")
        old.findings = "same-deps"
        old.save(0, {"x": 0})
        stage_dir = self.root / "shared_stage"

        def plain_write(tag: bytes, extra: bool = False):
            (stage_dir / "000").mkdir(parents=True, exist_ok=True)
            with open(stage_dir / "000/labels.png", "wb") as f:
                f.write(b"PNG-" + tag)
            with open(stage_dir / "000/parts.json", "wb") as f:
                f.write(b'{"tag":"' + tag + b'"}')
            if extra:
                with open(stage_dir / "000/stale.bin", "wb") as f:
                    f.write(b"stale-" + tag)
            return tag.decode()

        # First run populates stage_dir and links its files into old's findings store.
        self.assertEqual(old.measure("stage", "first", lambda: plain_write(b"first", extra=True), folder=stage_dir), "first")
        stored_labels = next((old.folder / "findings").glob("*/files/000/labels.png"))
        stored_parts = next((old.folder / "findings").glob("*/files/000/parts.json"))
        self.assertTrue(stored_labels.samefile(stage_dir / "000/labels.png"))
        old_snap = {
            p: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns)
            for p in (stored_labels, stored_parts)
        }

        # Fork into a new run and restart the stage in the same working folder with an ordinary open(path, "wb").
        new_run = self.root / "new_stage_run"
        new = layer_saves.Saves(new_run / "steps/rounds", old.folder / "00.json")
        new.findings = "same-deps"
        self.assertEqual(new.measure("stage", "second", lambda: plain_write(b"second"), folder=stage_dir), "second")

        # Older run's stored files keep exact bytes, inode, and mtime; stale linked file was cleared from stage_dir.
        for p, (raw, ino, mtime) in old_snap.items():
            self.assertEqual(p.read_bytes(), raw)
            self.assertEqual(p.stat().st_ino, ino)
            self.assertEqual(p.stat().st_mtime_ns, mtime)
        self.assertEqual((stage_dir / "000/labels.png").read_bytes(), b"PNG-second")
        self.assertFalse(stored_labels.samefile(stage_dir / "000/labels.png"))
        self.assertFalse((stage_dir / "000/stale.bin").exists())


if __name__ == "__main__":
    unittest.main()
