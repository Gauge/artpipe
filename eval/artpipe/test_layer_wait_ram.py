"""Tests for waiting-state main-RAM reductions in layer fill, layerise, and layer_discover.propose."""
import gc
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import layer_again
import layer_depth
import layer_discover
import layer_fill
import layer_fill_model
import layer_parts
import layer_steps
import layerset
import lease_ram
import source_recipe


def _proc_held_mib():
    vals = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            if k in ("RssAnon", "RssShmem"):
                vals[k] = int(v.split()[0]) / 1024.0
    return vals.get("RssAnon", 0.0) + vals.get("RssShmem", 0.0)


def _make_layers(w, h, n_layers=6):
    rng = np.random.default_rng(17)
    rgb = rng.integers(30, 225, (h, w, 3), dtype=np.uint8)
    source = np.dstack([rgb, np.full((h, w), 255, dtype=np.uint8)])
    ls = layerset.LayerSet(w, h)
    ls.add("background", source.copy(), z=0, role="background")
    cols = max(1, int(np.ceil(np.sqrt(n_layers - 1))))
    rws = max(1, int(np.ceil((n_layers - 1) / cols)))
    cw, ch = max(4, w // cols), max(4, h // rws)
    for i in range(n_layers - 1):
        r, c = divmod(i, cols)
        y0, y1 = max(0, r * ch - ch // 8), min(h, (r + 1) * ch + ch // 8)
        x0, x1 = max(0, c * cw - cw // 8), min(w, (c + 1) * cw + cw // 8)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[y0:y1, x0:x1, :3] = rgb[y0:y1, x0:x1]
        rgba[y0:y1, x0:x1, 3] = 255
        role = "figure" if i == 0 else "element"
        ls.add(f"fig_{i}" if i == 0 else f"obj_{i:02d}", rgba, z=i + 1, role=role)
    return ls, source


class LayerWaitRamTests(unittest.TestCase):
    def test_fill_and_spilled_backup_are_byte_for_byte_identical(self):
        ls_base, source = _make_layers(96, 64, n_layers=5)
        recipe = source_recipe.plain()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        td = Path(tmp.name)

        def fake_runner(steps, seed):
            reports, dirs = {}, {}
            for st in steps:
                d = td / f"out_{st['id']}"
                d.mkdir(parents=True, exist_ok=True)
                fname = "retouched.png" if st.get("kind") == "repaint" else "pass-01.png" if st.get("kind") == "edit" else "layered.png"
                Image.fromarray(source[..., :3], "RGB").save(d / fname)
                if st.get("kind") == "repaint":
                    (d / "crop.json").write_text(json.dumps({"leak": {"outside_share": 0.0}}), encoding="utf-8")
                reports[st["id"]] = {"id": st["id"], "state": "ok"}
                dirs[st["id"]] = d
            return reports, dirs

        # Reference: in-memory backup + copying fill
        with (patch.object(layer_fill_model._LayerBackup, "SPILL_BYTES", 10**12),
              patch("layer_fill_check.look", lambda *a, **k: None),
              patch.object(layer_depth, "estimate", lambda files, **kw: [np.zeros((64, 96), np.float32) for _ in files])):
            ref_layers, ref_rep = layer_steps.fill(
                ls_base, source, engine="source", recipe=recipe, runner=fake_runner, in_place=False
            )

        # Optimized: spilled backup (SPILL_BYTES=0) + in_place=True
        ls_opt = ls_base.copy()
        with (patch.object(layer_fill_model._LayerBackup, "SPILL_BYTES", 0),
              patch("layer_fill_check.look", lambda *a, **k: None),
              patch.object(layer_depth, "estimate", lambda files, **kw: [np.zeros((64, 96), np.float32) for _ in files])):
            opt_layers, opt_rep = layer_steps.fill(
                ls_opt, source, engine="source", recipe=recipe, runner=fake_runner, in_place=True
            )

        self.assertEqual([la.name for la in ref_layers.layers], [la.name for la in opt_layers.layers])
        for a, b in zip(ref_layers.layers, opt_layers.layers):
            self.assertTrue(np.array_equal(a.rgba, b.rgba), f"RGBA mismatch on layer {a.name}")
            self.assertTrue(np.array_equal(a.completed, b.completed), f"completed mismatch on layer {a.name}")
        self.assertEqual(ref_rep["engine"], opt_rep["engine"])
        self.assertEqual(ref_rep["cpu"], opt_rep["cpu"])

    def test_spilled_backup_restores_byte_for_byte_on_engine_failure_and_cleans_up(self):
        ls, source = _make_layers(64, 48, n_layers=4)
        ls, _ = layer_fill.fill_layers(ls, in_place=True)
        orig = {la.name: la.rgba.copy() for la in ls.layers}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stage = Path(tmp.name)

        def boom(jobs, **kwargs):
            # Mutate a layer before raising so rollback must restore every pixel
            jobs[0]["layers"].layers[0].rgba[...] = 123
            raise RuntimeError("synthetic boom")

        backup = layer_fill_model._LayerBackup([{"layers": ls}], [0], stage / "snap")
        try:
            # Force spill
            backup.cleanup()
            with patch.object(layer_fill_model._LayerBackup, "SPILL_BYTES", 0):
                backup = layer_fill_model._LayerBackup([{"layers": ls}], [0], stage / "snap")
            self.assertTrue(bool(backup._disk))
            self.assertFalse(bool(backup._mem))
            job = {"layers": ls, "source": source, "targets": {"background": np.ones((48, 64), bool)}, "report": {}}
            layer_fill_model._guarded([job], "source", lambda: boom([job]), backup=(backup, [0]))
            for la in ls.layers:
                self.assertTrue(np.array_equal(la.rgba, orig[la.name]), f"Rollback failed on {la.name}")
            self.assertIn("synthetic boom", job["report"]["background"]["error"])
        finally:
            backup.cleanup()
        self.assertFalse((stage / "snap").exists())

    def test_scene_view_and_context_do_not_mutate_visibility(self):
        ls, _ = _make_layers(48, 32, n_layers=4)
        ls.layers[1].visible = False
        before = [la.visible for la in ls.layers]
        _ = layer_fill.scene_view(ls, layer_fill.scene_layers(ls))
        _ = layer_fill_model._context(ls, ls.layers[2].name)
        self.assertEqual([la.visible for la in ls.layers], before)

    def test_other_readers_keep_seeing_the_original_visibility(self):
        ls, _ = _make_layers(48, 32, n_layers=4)
        before = [layer.visible for layer in ls.layers]

        def composite(view):
            self.assertIsNot(view, ls)
            self.assertEqual([layer.visible for layer in ls.layers], before)
            self.assertIs(view.layers[0].rgba, ls.layers[0].rgba)
            return np.zeros((32, 48, 4), dtype=np.uint8)

        with patch.object(layerset.LayerSet, "composite", composite):
            layer_fill.scene_view(ls, layer_fill.scene_layers(ls))
            layer_fill_model._context(ls, ls.layers[1].name)

    def test_partial_disk_snapshot_is_removed_after_a_failed_write(self):
        ls, _ = _make_layers(48, 32, n_layers=3)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "backup"

            def disk_full(path, _):
                path.write_bytes(b"partial")
                raise OSError("No space left on device")

            with (patch.object(layer_fill_model._LayerBackup, "SPILL_BYTES", 0),
                  patch("numpy.save", side_effect=disk_full),
                  self.assertRaisesRegex(OSError, "No space")):
                layer_fill_model._LayerBackup([{"layers": ls}], [0], root)
            self.assertFalse(root.exists())

    def test_cancel_restores_the_pixels_and_removes_the_disk_snapshot(self):
        ls, _ = _make_layers(48, 32, n_layers=3)
        job = {"layers": ls, "targets": {"background": np.ones((32, 48), bool)}, "report": {}}
        before = ls.layers[0].rgba.copy()

        def cancel():
            ls.layers[0].rgba[...] = 0
            raise SystemExit(143)

        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            with (patch.object(layer_fill_model._LayerBackup, "SPILL_BYTES", 0),
                  self.assertRaises(SystemExit)):
                layer_fill_model._guarded([job], "source", cancel, stage=stage)
            self.assertFalse((stage / "before").exists())
        np.testing.assert_array_equal(ls.layers[0].rgba, before)

    def test_propose_runs_depth_before_finds_and_frees_finds_before_parts_wait(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        td = Path(tmp.name)
        pic = td / "pic.png"
        Image.new("RGB", (64, 48), (100, 120, 140)).save(pic)
        order = []
        refs = []

        def fake_depth(images, **kwargs):
            order.append("depth")
            return [np.zeros((48, 64), dtype=np.float32)]

        def fake_look_for(*args, **kwargs):
            order.append("look_for")
            m = np.zeros((48, 64), dtype=np.float32)
            m[8:40, 8:56] = 1.0
            find_obj = {"word": "box", "source": "vocabulary", "role": "object", "score": 0.9, "mask": m}
            again = m * 0.75
            again[8:12] = 0
            refs.extend((weakref.ref(m), weakref.ref(again)))
            return [find_obj, {**find_obj, "word": "crate", "score": 0.6, "mask": again}]

        def fake_closer(*args, **kwargs):
            order.append("closer look")
            m = np.zeros((48, 64), dtype=np.float32)
            m[2:7, 2:20] = 1.0
            refs.append(weakref.ref(m))
            return [{"word": "lid", "source": "vocabulary", "role": "object", "score": 0.9, "mask": m, "cut": False, "canvas": 0, "at": (0, 0, 64, 48)}]

        def fake_parts_search(rgb, rows, wanted, workdir, priority=1):
            order.append("parts_search")
            gc.collect()
            own = [r[key] for r in rows for key in ("mask", "soft") if key in r]     # a row may keep the array it was found with
            held = [ref() for ref in refs]
            self.assertEqual([], [i for i, m in enumerate(held) if m is not None and not any(m is o for o in own)],
                             "a raw finds mask was still pinned in memory during layer_parts.search wait")
            self.assertTrue(any(m is None for m in held))
            return {n: [] for n in wanted}

        with (patch.object(layer_depth, "estimate", side_effect=fake_depth),
              patch.object(layer_discover, "look_for", side_effect=fake_look_for),
              patch.object(layer_again, "look", side_effect=fake_closer),
              patch.object(layer_parts, "search", side_effect=fake_parts_search)):
            layer_discover.propose(pic, workdir=td, tiles=True, apart={"box": []})
        self.assertEqual(order, ["depth", "look_for", "closer look", "parts_search"])

    def test_2mp_20_layer_guarded_wait_stays_under_1536_mib(self):
        w, h = 1920, 1080
        lease_ram.trim_host_ram()
        before = _proc_held_mib()       # in a full suite the modules run earlier in this process left up to 2 GiB
        ls, source = _make_layers(w, h, n_layers=20)
        # Mark a hidden strip on each layer so guarded() runs its backup + source passes without heavy CPU fill
        for i, la in enumerate(ls.layers):
            comp = np.zeros((h, w), dtype=bool)
            if i == 0:
                comp[100:260, 100:260] = True
            la.completed = comp
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        td = Path(tmp.name)
        recipe = source_recipe.plain()
        wait_held = []

        def fake_runner(steps, seed):
            wait_held.append(_proc_held_mib() - before)
            reports, dirs = {}, {}
            for st in steps:
                d = td / f"out_{st['id']}"
                d.mkdir(parents=True, exist_ok=True)
                fname = "retouched.png" if st.get("kind") == "repaint" else "pass-01.png" if st.get("kind") == "edit" else "layered.png"
                Image.fromarray(source[..., :3], "RGB").save(d / fname)
                if st.get("kind") == "repaint":
                    (d / "crop.json").write_text(json.dumps({"leak": {"outside_share": 0.0}}), encoding="utf-8")
                reports[st["id"]] = {"id": st["id"], "state": "ok"}
                dirs[st["id"]] = d
            return reports, dirs

        with (patch("layer_fill_check.look", lambda *a, **k: None),
              patch.object(layer_depth, "estimate", lambda files, **kw: [np.zeros((h, w), np.float32) for _ in files])):
            layer_fill_model.guarded(
                [{"layers": ls, "source": source}], engine="source", recipe=recipe, runner=fake_runner, check="off"
            )
        self.assertTrue(wait_held)
        self.assertLess(max(wait_held), 1536.0, f"2-MP 20-layer waiting Held RAM exceeded 1.5 GiB: {wait_held}")


if __name__ == "__main__":
    unittest.main()
