"""Tests for bounded CPU parallel pool and byte-exact parity against sequential execution."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))

import ground_shade
import layer_fill_check
import layer_fill_shared
import layer_leftovers
import layer_pool


def _double_value(x):
    if x == -1:
        raise ValueError("sentinel error")
    return x * 2


class TestLayerPool(unittest.TestCase):
    def test_map_ordered_and_error(self):
        with patch.dict(os.environ, {"ARTPIPE_CPU_WORKERS": "2"}):
            out = layer_pool.map_ordered(layer_leftovers._went_along_task, [])
            self.assertEqual(out, [])
            # Use a module-level function in tools/artpipe (`layer_saves._sha`)
            import layer_saves

            payloads = [f"item-{i}".encode() for i in range(6)]
            par = layer_pool.map_ordered(layer_saves._sha, payloads)
            seq = [layer_saves._sha(p) for p in payloads]
            self.assertEqual(par, seq)

        with patch.dict(os.environ, {"ARTPIPE_CPU_WORKERS": "1"}):
            self.assertEqual(layer_pool.worker_limit(6), 1)
        with patch.object(layer_pool, "_available_memory_bytes", return_value=16 * 1024 ** 3):
            with patch.dict(os.environ, {"ARTPIPE_CPU_WORKERS": "16"}):
                self.assertEqual(layer_pool.worker_limit(10), 4)
            with patch.dict(os.environ, {"ARTPIPE_CPU_WORKERS": ""}):
                with patch("os.cpu_count", return_value=64):
                    self.assertEqual(layer_pool.worker_limit(10), 4)
        with patch.object(layer_pool, "_available_memory_bytes", return_value=5 * 1024 ** 3):
            with patch.dict(os.environ, {"ARTPIPE_CPU_WORKERS": "4"}):
                self.assertEqual(layer_pool.worker_limit(10), 1)

    def test_ground_shade_parallel_matches_sequential(self):
        rng = np.random.default_rng(7)
        h, w = 480, 480
        bg = rng.integers(140, 190, (h, w, 3), dtype=np.uint8)
        y, x = np.mgrid[:h, :w]
        thing = (x - 180) ** 2 + (y - 220) ** 2 < 60 ** 2
        shadow = ((x - 270) ** 2 + (y - 240) ** 2 < 55 ** 2) & ~thing
        src = bg.copy()
        src[shadow] = (src[shadow] * 0.55).astype(np.uint8)
        src[thing] = (200, 60, 50)
        drafts = []
        for k in range(3):
            d = bg.copy()
            d = np.clip(d.astype(np.int16) + k - 1, 0, 255).astype(np.uint8)
            drafts.append((d, np.ones((h, w), bool)))

        with patch.dict(os.environ, {"ARTPIPE_CPU_WORKERS": "1"}):
            g_seq, u_seq = ground_shade.goes_with(src, drafts, thing)
        with patch.dict(os.environ, {"ARTPIPE_CPU_WORKERS": "3"}):
            g_par, u_par = ground_shade.goes_with(src, drafts, thing)

        np.testing.assert_array_equal(g_par, g_seq)
        np.testing.assert_array_equal(u_par, u_seq)

    def test_fill_check_cached_geometry_matches_fresh(self):
        rng = np.random.default_rng(11)
        h, w = 128, 128
        src = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
        y, x = np.mgrid[:h, :w]
        hole = (x - 64) ** 2 + (y - 64) ** 2 < 24 ** 2
        comp1 = src.copy()
        comp1[hole] = rng.integers(80, 180, (int(hole.sum()), 3), dtype=np.uint8)
        comp2 = src.copy()
        comp2[hole] = rng.integers(90, 170, (int(hole.sum()), 3), dtype=np.uint8)
        rgba1 = np.dstack([comp1, np.full((h, w), 255, dtype=np.uint8)])
        rgba2 = np.dstack([comp2, np.full((h, w), 255, dtype=np.uint8)])

        layer_fill_check._CHECK_MEMORY.clear()
        m1 = layer_fill_check.measure(rgba1, hole, src)
        m2_cached = layer_fill_check.measure(rgba2, hole, src)
        o1 = layer_fill_check.outline(comp1, hole)
        o2_cached = layer_fill_check.outline(comp2, hole)
        k1 = layer_fill_check.kept(comp1, src, hole)
        k2_cached = layer_fill_check.kept(comp2, src, hole)

        layer_fill_check._CHECK_MEMORY.clear()
        m2_fresh = layer_fill_check.measure(rgba2, hole, src)
        o2_fresh = layer_fill_check.outline(comp2, hole)
        k2_fresh = layer_fill_check.kept(comp2, src, hole)

        self.assertEqual(m2_cached, m2_fresh)
        self.assertEqual(o2_cached, o2_fresh)
        self.assertEqual(k2_cached, k2_fresh)
        self.assertIsInstance(m1, dict)
        self.assertIsInstance(o1, float)
        self.assertIsInstance(k1, float)

        cache = {}
        c1 = layer_fill_shared._check_outside_changes(src, comp1, hole, _step_cache=cache)
        c2_cached = layer_fill_shared._check_outside_changes(src, comp2, hole, _step_cache=cache)
        c2_fresh = layer_fill_shared._check_outside_changes(src, comp2, hole, _step_cache=None)
        self.assertEqual(c2_cached, c2_fresh)
        self.assertIsInstance(c1, dict)

    def test_release_reopens_cleanly_and_clears_shared_pool(self):
        import call_memory
        import layer_saves
        import lease_ram

        layer_pool.release()
        self.addCleanup(layer_pool.release)
        payloads = [f"reopen-{i}".encode() for i in range(6)]
        with patch.dict(os.environ, {"ARTPIPE_CPU_WORKERS": "2"}):
            with patch.object(layer_pool, "_available_memory_bytes", return_value=16 * 1024 ** 3):
                first = layer_pool.map_ordered(layer_saves._sha, payloads)
                self.assertEqual(layer_pool.active_count(), 2)
                mem = call_memory.BoundedMemory(max_entries=4, pool=call_memory.SHARED_POOL)
                mem.put(b"k", np.zeros((64, 64, 3), dtype=np.uint8))
                self.assertGreater(call_memory.SHARED_POOL.stats()["bytes"], 0)

                lease_ram.trim_host_ram()
                self.assertEqual(layer_pool.active_count(), 0)
                self.assertEqual(call_memory.SHARED_POOL.stats()["bytes"], 0)

                second = layer_pool.map_ordered(layer_saves._sha, payloads)
                self.assertEqual(first, second)
                self.assertEqual(layer_pool.active_count(), 2)
                layer_pool.release()
                self.assertEqual(layer_pool.active_count(), 0)

    def test_queue_entry_releases_pool_before_submit(self):
        import tempfile
        import broker
        import broker_runner
        import layer_saves

        layer_pool.release()
        self.addCleanup(layer_pool.release)
        with tempfile.TemporaryDirectory() as tmp:
            q = broker.Broker(Path(tmp))
            self.addCleanup(q.close)
            seen_active = []
            orig_submit = q.submit

            def spy_submit(*args, **kwargs):
                seen_active.append(layer_pool.active_count())
                return orig_submit(*args, **kwargs)

            with (patch.dict(os.environ, {"ARTPIPE_CPU_WORKERS": "2"}),
                  patch.object(layer_pool, "_available_memory_bytes", return_value=16 * 1024 ** 3),
                  patch.object(broker_runner, "Broker", return_value=q),
                  patch.object(q, "submit", side_effect=spy_submit)):
                layer_pool.map_ordered(layer_saves._sha, [b"a", b"b", b"c"])
                self.assertEqual(layer_pool.active_count(), 2)
                with broker_runner.worker_ticket({"model": "sam3", "transient": True, "resources": {"vram_mib": 4000}}, 2):
                    pass
                self.assertEqual(seen_active, [0])

                layer_pool.map_ordered(layer_saves._sha, [b"a", b"b", b"c"])
                self.assertEqual(layer_pool.active_count(), 2)
                with broker_runner.gpu({"model": "test", "resources": {}}, 2, None):
                    pass
                self.assertEqual(seen_active, [0, 0])

    def test_stack_spill_during_hidden_preserves_exact_bytes(self):
        import tempfile
        import layer_rounds
        import layer_saves

        rng = np.random.default_rng(19)
        h, w = 64, 64
        src = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        bg = np.ones((h, w), bool)
        fg1 = np.zeros((h, w), bool)
        fg1[8:24, 8:24] = True
        fg2 = np.zeros((h, w), bool)
        fg2[36:52, 36:52] = True
        rows = [
            {"name": "ground", "role": "scene", "mask": bg & ~(fg1 | fg2), "box": [0, 0, w, h], "depth": [0.8, 0.9]},
            {"name": "a", "role": "object", "mask": fg1, "box": [8, 8, 24, 24], "depth": [0.1, 0.2]},
            {"name": "b", "role": "object", "mask": fg2, "box": [36, 36, 52, 52], "depth": [0.4, 0.5]},
        ]
        tree = {"parts": [
            {"name": "ground", "role": "scene", "over": []},
            {"name": "a", "role": "object", "over": ["b", "ground"]},
            {"name": "b", "role": "object", "over": ["ground"]},
        ], "orders": [{"front": "a", "behind": "b"}]}
        with tempfile.TemporaryDirectory() as tmp:
            saves = layer_saves.Saves(Path(tmp) / "rounds")
            ls_with_saves, _ = layer_rounds.run(src, [dict(r) for r in rows], {k: list(v) for k, v in tree.items()},
                                                saves=saves, budget=4)
            ls_plain, _ = layer_rounds.run(src, [dict(r) for r in rows], {k: list(v) for k, v in tree.items()},
                                           saves=None, budget=4)
        self.assertEqual(ls_with_saves.names(), ls_plain.names())
        for name in ls_plain.names():
            np.testing.assert_array_equal(ls_with_saves.get(name).rgba, ls_plain.get(name).rgba)


if __name__ == "__main__":
    unittest.main()
