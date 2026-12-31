"""Tests for shared bounded full-content call memory on registration, tone, seam, Lab and fill checks."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import call_memory  # noqa: E402
import draft_join  # noqa: E402
import layer_fill_check  # noqa: E402
import seam_cut  # noqa: E402
from checks import colour  # noqa: E402


class CallMemoryTest(unittest.TestCase):
    def test_bounds_entries_and_bytes_with_lru_eviction(self):
        mem = call_memory.BoundedMemory(max_entries=3, max_bytes=2048)
        a = np.ones((16, 16), dtype=np.uint8)
        k1, k2, k3, k4 = [call_memory.content_key("k", i) for i in range(4)]
        mem.put(k1, a)
        mem.put(k2, a * 2)
        mem.put(k3, a * 3)
        self.assertEqual(mem.stats()["entries"], 3)
        # Touch k1 so k2 becomes LRU
        got = mem.get(k1)
        np.testing.assert_array_equal(got, a)
        mem.put(k4, a * 4)
        self.assertEqual(mem.stats()["entries"], 3)
        self.assertTrue(call_memory.is_missing(mem.get(k2)))
        self.assertFalse(call_memory.is_missing(mem.get(k1)))
        self.assertFalse(call_memory.is_missing(mem.get(k4)))

        # Byte limit evicts old entries and skips oversized single entries
        tight = call_memory.BoundedMemory(max_entries=10, max_bytes=800)
        b = np.zeros(500, dtype=np.uint8)
        tight.put(k1, b)
        tight.put(k2, b)
        self.assertLessEqual(tight.stats()["bytes"], 800)
        self.assertEqual(tight.stats()["entries"], 1)
        self.assertTrue(call_memory.is_missing(tight.get(k1)))
        big = np.zeros(2000, dtype=np.uint8)
        tight.put(k3, big)
        self.assertTrue(call_memory.is_missing(tight.get(k3)))
        self.assertLessEqual(tight.stats()["bytes"], 800)

    def test_shared_pool_evicts_oldest_across_memories_and_caps_total_bytes(self):
        pool = call_memory.MemoryPool(max_bytes=1600)
        m1 = call_memory.BoundedMemory(max_entries=10, pool=pool)
        m2 = call_memory.BoundedMemory(max_entries=10, pool=pool)
        chunk = np.zeros(500, dtype=np.uint8)  # 628 bytes with header -> 2 fit (1256), 3rd evicts oldest
        ka, kb, kc = [call_memory.content_key("p", i) for i in range(3)]
        m1.put(ka, chunk)
        m2.put(kb, chunk + 1)
        self.assertEqual(pool.stats()["entries"], 2)
        self.assertLessEqual(pool.stats()["bytes"], 1600)
        # Touch ka in m1 so kb in m2 becomes the globally oldest entry
        np.testing.assert_array_equal(m1.get(ka), chunk)
        m1.put(kc, chunk + 2)
        self.assertLessEqual(pool.stats()["bytes"], 1600)
        self.assertTrue(call_memory.is_missing(m2.get(kb)))
        self.assertFalse(call_memory.is_missing(m1.get(ka)))
        self.assertFalse(call_memory.is_missing(m1.get(kc)))
        # All 5 production memories share the single 256 MB SHARED_POOL
        self.assertEqual(call_memory.SHARED_POOL.max_bytes, 256 * 1024 * 1024)
        for mem in (
            draft_join._REGISTER_MEMORY,
            draft_join._TONE_MEMORY,
            seam_cut._SEAM_MEMORY,
            layer_fill_check._CHECK_MEMORY,
            colour._LAB_MEMORY,
        ):
            self.assertIs(mem.pool, call_memory.SHARED_POOL)

    def test_content_key_changes_on_single_pixel_or_type_change(self):
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr2 = arr.copy()
        arr2[17, 23, 1] = 1
        self.assertNotEqual(call_memory.content_key(arr), call_memory.content_key(arr2))
        self.assertNotEqual(call_memory.content_key(True), call_memory.content_key(1))
        self.assertNotEqual(call_memory.content_key(Image.fromarray(arr)), call_memory.content_key(arr))
        self.assertEqual(call_memory.content_key(0.0), call_memory.content_key(-0.0))

    def test_clones_prevent_caller_mutation_of_cached_values(self):
        mem = call_memory.BoundedMemory(max_entries=4, max_bytes=1024 * 1024)
        k = call_memory.content_key("mut")
        arr = np.full((8, 8, 3), 50, dtype=np.uint8)
        val = {"arr": arr, "items": [1, 2], "im": Image.fromarray(arr)}
        mem.put(k, val)
        arr[:] = 0
        val["items"].append(99)
        first = mem.get(k)
        np.testing.assert_array_equal(first["arr"], 50)
        self.assertEqual(first["items"], [1, 2])
        first["arr"][:] = 255
        first["items"].append(77)
        second = mem.get(k)
        np.testing.assert_array_equal(second["arr"], 50)
        self.assertEqual(second["items"], [1, 2])
        np.testing.assert_array_equal(np.asarray(second["im"]), 50)

    def test_register_join_hits_on_identical_and_misses_on_1px_change(self):
        draft_join._REGISTER_MEMORY.clear()
        y, x = np.mgrid[:96, :96]
        src = np.dstack([
            (100 + 40 * np.sin(x / 5.0)).astype(np.uint8),
            (120 + 40 * np.cos(y / 6.0)).astype(np.uint8),
            (140 + 30 * np.sin((x + y) / 7.0)).astype(np.uint8),
        ])
        draft = np.dstack([np.roll(src, 1, axis=1), np.full((96, 96), 255, np.uint8)])
        cover = (x > 34) & (x < 62) & (y > 34) & (y < 62)
        ref = ~cover
        kept = np.zeros((96, 96), bool)

        with mock.patch.object(draft_join, "align_thing", wraps=draft_join.align_thing) as spy:
            m1, w1, b1 = draft_join._register_join(src, draft, cover, ref, kept, False)
            calls_first = spy.call_count
            self.assertGreater(calls_first, 0)
            m2, w2, b2 = draft_join._register_join(src, draft, cover, ref, kept, False)
            self.assertEqual(spy.call_count, calls_first)
            self.assertEqual((w1, b1), (w2, b2))
            if m1 is None:
                self.assertIsNone(m2)
            else:
                np.testing.assert_array_equal(m1[0], m2[0])
                np.testing.assert_array_equal(m1[1], m2[1])
                m2[0][:] = -1.0
                m3, _, _ = draft_join._register_join(src, draft, cover, ref, kept, False)
                np.testing.assert_array_equal(m1[0], m3[0])

            draft_diff = draft.copy()
            draft_diff[5, 5, 0] ^= 1
            draft_join._register_join(src, draft_diff, cover, ref, kept, False)
            self.assertGreater(spy.call_count, calls_first)

    def test_seam_and_checks_and_lab_cache_identically(self):
        seam_cut._SEAM_MEMORY.clear()
        layer_fill_check._CHECK_MEMORY.clear()
        colour._LAB_MEMORY.clear()

        y, x = np.mgrid[:80, :80]
        src = np.full((80, 80, 3), (140, 130, 120), np.uint8)
        src[y % 16 < 2] = (90, 85, 80)
        draft = np.clip(src.astype(int) + 10, 0, 255).astype(np.uint8)
        cover = (x > 25) & (x < 55) & (y > 25) & (y < 55)

        s1 = seam_cut.find_seam(src, draft, cover, joined=True)
        s2 = seam_cut.find_seam(src, draft, cover, joined=True)
        np.testing.assert_array_equal(s1["out_rgb"], s2["out_rgb"])
        np.testing.assert_array_equal(s1["take_draft"], s2["take_draft"])
        self.assertEqual(seam_cut._SEAM_MEMORY.stats()["hits"], 1)

        rgba = np.dstack([draft, np.full((80, 80), 255, np.uint8)])
        self.assertEqual(layer_fill_check.measure(rgba, cover, src), layer_fill_check.measure(rgba, cover, src))
        self.assertEqual(layer_fill_check.outline(draft, cover), layer_fill_check.outline(draft, cover))
        self.assertEqual(layer_fill_check.kept(draft, src, cover), layer_fill_check.kept(draft, src, cover))
        self.assertEqual(layer_fill_check.points(draft, cover), layer_fill_check.points(draft, cover))
        self.assertGreaterEqual(layer_fill_check._CHECK_MEMORY.stats()["hits"], 4)

        lab1 = colour.srgb_to_lab(src, dtype=np.float32)
        lab2 = colour.srgb_to_lab(src, dtype=np.float32)
        np.testing.assert_array_equal(lab1, lab2)
        self.assertEqual(colour._LAB_MEMORY.stats()["hits"], 1)
        lab2[:] = 0.0
        np.testing.assert_array_equal(lab1, colour.srgb_to_lab(src, dtype=np.float32))
        src2 = src.copy()
        src2[10, 10, 0] ^= 1
        self.assertFalse(np.array_equal(lab1, colour.srgb_to_lab(src2, dtype=np.float32)))

    def test_palette_packed_order_matches_unique_rows_bit_for_bit(self):
        rng = np.random.default_rng(42)
        for n, scale in ((0, 1.0), (50, 1.0), (20_000, 1.0), (2000, 50.0)):
            lab = rng.uniform([-10.0, -120.0, -120.0], [110.0, 120.0, 120.0], size=(n, 3)) * scale
            if n:
                cells, counts = np.unique(np.floor(lab / 6).astype(int), axis=0, return_counts=True)
                keep = counts >= max(3, 0.0005 * len(lab))
                expected = (cells[keep if keep.any() else slice(None)] + 0.5) * 6
            else:
                expected = np.empty((0, 3), dtype=np.float64)
            got = layer_fill_check._palette(lab)
            np.testing.assert_array_equal(got, expected)


if __name__ == "__main__":
    unittest.main()
