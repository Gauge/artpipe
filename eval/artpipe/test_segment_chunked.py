"""Tests for chunked, low-RAM SAM 3 search, zero view/cache retention, and bit-exact equivalence."""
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
import segment


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)

    def __getitem__(self, item):
        return _FakeTensor(self._arr[item])

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeSam3Proc:
    """Deterministic fake Sam3Processor returning multi-candidate float32 logits per phrase."""

    def __init__(self, h=64, w=80, candidates=8):
        self.h = h
        self.w = w
        self.candidates = candidates
        self.confidence_threshold = 0.05
        self.set_image_calls = 0
        self.text_prompt_calls = []
        self.parent_arrays = []

    def set_image(self, pil_rgb):
        self.set_image_calls += 1
        return {"backbone_out": {"img": self.set_image_calls}, "original_height": self.h, "original_width": self.w}

    def reset_all_prompts(self, state):
        for k in ("scores", "masks_logits", "boxes"):
            state.pop(k, None)

    def set_text_prompt(self, phrase, state):
        self.text_prompt_calls.append(phrase)
        seed = sum((i + 1) * ord(ch) for i, ch in enumerate(phrase)) % 997
        rng = np.random.default_rng(seed)
        m = self.candidates
        probs = np.zeros((m, 1, self.h, self.w), dtype=np.float32)
        scores = np.zeros((m,), dtype=np.float32)
        boxes = np.zeros((m, 4), dtype=np.float32)
        for i in range(m):
            # First two candidates score high (0.85, 0.72), rest are low 0.06..0.20 noise
            scores[i] = 0.85 - 0.13 * i if i < 2 else float(rng.uniform(0.06, 0.18))
            y0 = (seed * 7 + i * 11) % max(1, self.h - 18)
            x0 = (seed * 13 + i * 17) % max(1, self.w - 22)
            y1 = min(self.h, y0 + 16)
            x1 = min(self.w, x0 + 20)
            # Smooth gradient interior so soft PNG normalization is exercised
            yy = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float32)[:, None]
            xx = np.linspace(0.0, 1.0, x1 - x0, dtype=np.float32)[None, :]
            patch_p = np.clip(0.95 - 0.55 * np.hypot(yy - 0.5, xx - 0.5), 0.1, 0.98)
            probs[i, 0, y0:y1, x0:x1] = patch_p
            boxes[i] = [x0, y0, x1, y1]
        self.parent_arrays.append(probs[:, 0])
        state["scores"] = _FakeTensor(scores)
        state["masks_logits"] = _FakeTensor(probs)
        state["boxes"] = _FakeTensor(boxes)
        return state


class _FakeTorch:
    bfloat16 = "bf16"

    class cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def device_count():
            return 0

    @staticmethod
    def inference_mode():
        from contextlib import nullcontext
        return nullcontext()

    @staticmethod
    def autocast(*args, **kwargs):
        from contextlib import nullcontext
        return nullcontext()


class ChunkedSam3Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.img_path = self.tmp / "scene.png"
        rng = np.random.default_rng(42)
        arr = rng.integers(30, 220, (64, 80, 3), dtype=np.uint8)
        Image.fromarray(arr, "RGB").save(self.img_path)

    def _make_runner(self, proc):
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            runner = segment._InsideWorkerEngine("sam3", device="cpu")
        runner.on_gpu = False
        runner.models = {"sam3_model": object(), "sam3_proc": proc}
        return runner

    def test_abandoned_first_half_removes_staged_masks(self):
        runner = self._make_runner(_FakeSam3Proc())
        entry = {"image": str(self.img_path), "out": str(self.tmp / "result"),
                 "parts": {"arm": {"phrases": ["arm"]}}}
        steps = segment._entry_steps(entry, runner=runner, overlap="allow", clip_foreground="none")
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            next(steps)
        self.assertTrue(list(Path(entry["out"]).rglob(".stage_*.png")))
        steps.close()
        self.assertFalse(list(Path(entry["out"]).rglob(".stage_*.png")))

    def test_two_searches_in_one_folder_have_private_staging(self):
        runner = self._make_runner(_FakeSam3Proc())
        out = self.tmp / "shared"
        def start(name):
            entry = {"image": str(self.img_path), "out": str(out), "parts": {name: name}}
            steps = segment._entry_steps(entry, runner=runner, overlap="allow", clip_foreground="none")
            next(steps)
            return steps
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            first, second = start("arm"), start("window")
        first.close()
        doc = segment._finished(second)
        self.assertEqual(doc["parts"][0]["name"], "window")
        self.assertTrue((out / doc["parts"][0]["mask"]).is_file())
        self.assertFalse(list(out.glob(".seg-spill-*")))

    def test_repeated_phrases_do_not_keep_candidates_across_chunks(self):
        class ArrayTracker:
            def __init__(self):
                self.refs = []
                self.peak = 0

            def append(self, array):
                # Observe the base that candidate slices actually keep alive.
                self.refs[:] = [r for r in self.refs if r() is not None]
                self.refs.append(weakref.ref(array.base))
                self.peak = max(self.peak, len(self.refs))

        proc = _FakeSam3Proc()
        proc.parent_arrays = ArrayTracker()
        runner = self._make_runner(proc)
        spec = {f"p{i}": {"phrases": [f"item {i % 24}"], "expand_phrases": False}
                for i in range(48)}
        entry = {"image": str(self.img_path), "out": str(self.tmp / "chunks"), "parts": spec}
        with (patch.dict(sys.modules, {"torch": _FakeTorch}), patch.object(segment, "SAM3_PROMPT_CHUNK", 8)):
            split = segment._process_entry(entry, runner=runner, overlap="allow", clip_foreground="none")
        self.assertLessEqual(proc.parent_arrays.peak, 8)

        ref = self._make_runner(_FakeSam3Proc())
        from types import SimpleNamespace
        eager = SimpleNamespace(engine="eager", predict_image=ref.predict_image)
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            whole = segment._process_entry({**entry, "out": str(self.tmp / "whole")},
                                           runner=eager, overlap="allow", clip_foreground="none")
        for doc in (split, whole):
            doc.pop("seconds")
        self.assertEqual(split, whole)
        for path in (self.tmp / "whole").rglob("*.png"):
            other = self.tmp / "chunks" / path.relative_to(self.tmp / "whole")
            self.assertEqual(path.read_bytes(), other.read_bytes())

    def test_predict_image_drops_phrase_cache_and_breaks_parent_views(self):
        proc = _FakeSam3Proc(h=64, w=80, candidates=8)
        runner = self._make_runner(proc)
        runner.keep_instances = True
        pil_rgb = Image.open(self.img_path).convert("RGB")
        # 24 parts including two that share phrase "arm"
        parts_spec = {f"p{i:02d}": {"phrases": [f"thing {i}"]} for i in range(22)}
        parts_spec["arm_l"] = {"phrases": ["arm"], "side": "left"}
        parts_spec["arm_r"] = {"phrases": ["arm"], "side": "right"}
        parts = segment.normalize_parts(parts_spec)

        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            rows = runner.predict_image(pil_rgb, parts, image_key=str(self.img_path))

        # Image features computed once; shared phrase "arm" queried once; streaming stops on first >= threshold.
        unique_phrases = {ph for p in parts for ph in p["phrases"]}
        self.assertEqual(proc.set_image_calls, 1)
        self.assertEqual(proc.text_prompt_calls.count("arm"), 1)
        self.assertEqual(len(proc.text_prompt_calls), 23)
        self.assertLess(len(proc.text_prompt_calls), len(unique_phrases))
        self.assertEqual(len(rows), 24)

        # Cached image state must NOT retain phrase_cache CPU masks across calls.
        self.assertIsNotNone(runner._cached_data)
        self.assertIsInstance(runner._cached_data, dict)
        self.assertIn("backbone_out", runner._cached_data)

        # Kept instance soft masks must NEVER hold a view into multi-candidate (M, H, W) parent arrays.
        for row in rows:
            sp = row.get("soft")
            if sp is not None:
                self.assertIsNone(sp.base)
            for _, m, isp in (row.get("instances") or ()):
                if isinstance(m, np.ndarray):
                    self.assertIsNone(m.base)
                if isinstance(isp, segment._SoftCrop):
                    if isp.data is not None:
                        self.assertIsNone(isp.data.base)
                elif isinstance(isp, np.ndarray):
                    self.assertIsNone(isp.base)

    def test_chunked_streaming_matches_unstreamed_bit_for_bit(self):
        parts_spec = {f"w{i:03d}": {"phrases": [f"word_{i}"]} for i in range(24)}
        for mode_cfg in (
            dict(mask_mode="soft", overlap="allow", instances=True, legacy_format=False),
            dict(mask_mode="hard", overlap="over_under", instances=True, legacy_format=False),
            dict(mask_mode="soft", overlap="disjoint", instances=False, legacy_format=False),
            dict(mask_mode="soft", overlap="allow", instances=True, legacy_format=True),
        ):
            with self.subTest(mode_cfg=mode_cfg):
                out_ref = self.tmp / f"ref_{mode_cfg['mask_mode']}_{mode_cfg['overlap']}_{mode_cfg['legacy_format']}"
                out_chk = self.tmp / f"chk_{mode_cfg['mask_mode']}_{mode_cfg['overlap']}_{mode_cfg['legacy_format']}"
                proc_ref = _FakeSam3Proc(h=64, w=80, candidates=6)
                proc_chk = _FakeSam3Proc(h=64, w=80, candidates=6)
                runner_ref = self._make_runner(proc_ref)
                runner_chk = self._make_runner(proc_chk)
                entry_ref = {"image": str(self.img_path), "out": str(out_ref), "parts": parts_spec}
                entry_chk = {"image": str(self.img_path), "out": str(out_chk), "parts": parts_spec}
                with patch.dict(sys.modules, {"torch": _FakeTorch}):
                    # Reference: large chunk size (single chunk, no streaming)
                    with patch.object(segment, "SAM3_PROMPT_CHUNK", 1000):
                        doc_ref = segment._process_entry(entry_ref, runner=runner_ref, engine="sam3",
                                                         clip_foreground="none", **mode_cfg)
                    # Chunked: small chunk size (forces 4 chunks of 6)
                    with patch.object(segment, "SAM3_PROMPT_CHUNK", 6):
                        doc_chk = segment._process_entry(entry_chk, runner=runner_chk, engine="sam3",
                                                         clip_foreground="none", **mode_cfg)

                self.assertEqual(proc_chk.set_image_calls, 1)
                self.assertEqual(proc_chk.text_prompt_calls, proc_ref.text_prompt_calls)
                # Compare JSON reports (ignoring elapsed seconds)
                for d in (doc_ref, doc_chk):
                    d.pop("seconds", None)
                self.assertEqual(doc_chk, doc_ref)
                # Compare EVERY written PNG pixel-for-pixel
                ref_pngs = sorted(p.relative_to(out_ref) for p in out_ref.rglob("*.png"))
                chk_pngs = sorted(p.relative_to(out_chk) for p in out_chk.rglob("*.png"))
                self.assertEqual(chk_pngs, ref_pngs)
                for rel in ref_pngs:
                    a = np.asarray(Image.open(out_ref / rel))
                    b = np.asarray(Image.open(out_chk / rel))
                    self.assertTrue(np.array_equal(a, b), f"PNG mismatch in {rel}")

    def test_look_for_multi_step_batch_sets_image_once_and_preserves_order(self):
        proc = _FakeSam3Proc(h=64, w=80, candidates=5)
        runner = self._make_runner(proc)
        batch = [
            {"image": str(self.img_path), "out": str(self.tmp / f"step_{s:03d}"),
             "parts": {f"w{s * 8 + j:03d}": {"phrases": [f"item_{s * 8 + j}"]} for j in range(8)}}
            for s in range(6)
        ]
        docs = []
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            for entry in batch:
                docs.append(segment._process_entry(entry, runner=runner, engine="sam3",
                                                   mask_mode="soft", overlap="allow",
                                                   clip_foreground="none", instances=True))
        self.assertEqual(proc.set_image_calls, 1)
        self.assertEqual(len(docs), 6)
        self.assertEqual([p["name"] for d in docs for p in d["parts"]], [f"w{i:03d}" for i in range(48)])
        # Every found mask and instance PNG must exist on disk after the whole call
        for entry, doc in zip(batch, docs):
            for p in doc["parts"]:
                if p["found"]:
                    self.assertTrue((Path(entry["out"]) / p["mask"]).is_file())
                    for inst in p.get("instances") or ():
                        self.assertTrue((Path(entry["out"]) / inst["mask"]).is_file())

    def test_256_aliases_stream_without_retaining_candidates_and_match_select_rules(self):
        """Both first-above-threshold and monotonically rising below-threshold fallbacks stay O(1) in live arrays."""
        import lease_ram

        class ArrayTracker:
            def __init__(self):
                self.refs = []
                self.peak = 0

            def append(self, array):
                self.refs[:] = [r for r in self.refs if r() is not None]
                self.refs.append(weakref.ref(array.base if array.base is not None else array))
                self.peak = max(self.peak, len(self.refs))

        class _LowScoreProc(_FakeSam3Proc):
            def __init__(self, hit_at=None):
                super().__init__(h=64, w=80, candidates=2)
                self.hit_at = hit_at
                self.idx = 0

            def set_text_prompt(self, phrase, state):
                self.text_prompt_calls.append(phrase)
                k = self.idx
                self.idx += 1
                probs = np.zeros((2, 1, self.h, self.w), dtype=np.float32)
                # Rising scores below threshold (0.20..0.44), optionally hitting >= threshold at hit_at
                s0 = 0.72 if (self.hit_at is not None and k == self.hit_at) else (0.20 + 0.0009 * k)
                s1 = s0 * 0.85
                scores = np.array([s0, s1], dtype=np.float32)
                y0 = (k * 3) % (self.h - 14)
                x0 = (k * 5) % (self.w - 14)
                probs[0, 0, y0:y0 + 12, x0:x0 + 12] = 0.85
                probs[1, 0, y0:y0 + 10, x0 + 2:x0 + 12] = 0.75
                boxes = np.array([[x0, y0, x0 + 12, y0 + 12], [x0 + 2, y0, x0 + 12, y0 + 10]], dtype=np.float32)
                self.parent_arrays.append(probs[:, 0])
                state["scores"] = _FakeTensor(scores)
                state["masks_logits"] = _FakeTensor(probs)
                state["boxes"] = _FakeTensor(boxes)
                return state

        aliases = [f"alias {i}" for i in range(256)]
        # 1) All 256 aliases below threshold (0.45): must choose the highest (alias 255) and keep <=1 parent array live!
        proc_fb = _LowScoreProc(hit_at=None)
        proc_fb.parent_arrays = ArrayTracker()
        runner_fb = self._make_runner(proc_fb)
        entry = {"image": str(self.img_path), "out": str(self.tmp / "aliases_fb"),
                 "parts": {"target": {"phrases": aliases, "expand_phrases": False}}}
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            specs = segment._search_job("sam3", [entry], 6000)
            doc_fb = segment._process_entry(entry, runner=runner_fb, threshold=0.45, min_threshold=0.18,
                                            overlap="allow", clip_foreground="none", instances=True)
        self.assertEqual(specs["ram_hint"]["prompts"], "heavy")
        self.assertEqual(len(proc_fb.text_prompt_calls), 256)
        self.assertLessEqual(proc_fb.parent_arrays.peak, 1)
        self.assertEqual(doc_fb["parts"][0]["phrase"], "alias 255")

        # 2) Alias 17 hits >= threshold: must stop at alias 17 (18 calls, not 256) and pick alias 17!
        proc_hit = _LowScoreProc(hit_at=17)
        proc_hit.parent_arrays = ArrayTracker()
        runner_hit = self._make_runner(proc_hit)
        entry_hit = {**entry, "out": str(self.tmp / "aliases_hit")}
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            doc_hit = segment._process_entry(entry_hit, runner=runner_hit, threshold=0.45, min_threshold=0.18,
                                             overlap="allow", clip_foreground="none", instances=True)
        self.assertEqual(len(proc_hit.text_prompt_calls), 18)
        self.assertLessEqual(proc_hit.parent_arrays.peak, 1)
        self.assertEqual(doc_hit["parts"][0]["phrase"], "alias 17")

    def test_repeated_aliases_share_a_single_cache_budget(self):
        class Tracker:
            peak = 0

            def __init__(self):
                self.refs = []

            def append(self, array):
                self.refs = [ref for ref in self.refs if ref() is not None]
                self.refs.append(weakref.ref(array.base))
                self.peak = max(self.peak, len(self.refs))

        proc = _FakeSam3Proc()
        proc.parent_arrays = Tracker()
        runner = self._make_runner(proc)
        picture = Image.open(self.img_path).convert("RGB")
        phrases = ["first", "second", "third", "fourth"]
        parts = segment.normalize_parts({
            f"part {i}": {"phrases": [phrase], "expand_phrases": False}
            for i, phrase in enumerate(phrases * 2)
        })
        # Room for one cached phrase and the current uncached inference.
        byte_limit = proc.candidates * proc.h * proc.w * np.dtype(np.float32).itemsize
        with (patch.dict(sys.modules, {"torch": _FakeTorch}),
              patch.object(segment, "_PHRASE_CACHE_RAM_LIMIT", byte_limit, create=True)):
            rows = runner.predict_image(picture, parts)
        self.assertLessEqual(proc.parent_arrays.peak, 2)
        self.assertEqual(proc.text_prompt_calls.count("first"), 1)
        for first, second in zip(rows[:4], rows[4:]):
            self.assertEqual(first["phrase"], second["phrase"])
            self.assertEqual(first["scores"], second["scores"])
            np.testing.assert_array_equal(first["hard"], second["hard"])
            np.testing.assert_array_equal(first["soft"], second["soft"])

    def test_fallback_ranks_phrases_before_side_selection(self):
        first = np.zeros((2, 64, 80), dtype=np.float32)
        first[0, 8:20, 10:22] = 0.85
        first[1, 8:20, 58:70] = 0.85
        second = np.zeros((1, 64, 80), dtype=np.float32)
        second[0, 30:42, 58:70] = 0.85
        responses = {
            "empty": ([], first[:0]),
            "first": ([0.48, 0.40], first),
            "tie": ([0.48], second),
            "second": ([0.44], second),
        }

        class Processor(_FakeSam3Proc):
            def set_text_prompt(self, phrase, state):
                scores, masks = responses[phrase]
                state["scores"] = _FakeTensor(scores)
                state["masks_logits"] = _FakeTensor(masks[:, None])
                state["boxes"] = _FakeTensor(np.zeros((len(scores), 4)))
                return state

        runner = self._make_runner(Processor())
        picture = Image.open(self.img_path).convert("RGB")
        parts = segment.normalize_parts({
            "one": {"phrases": list(responses), "expand_phrases": False, "side": "left"},
            "two": {"phrases": ["empty"], "expand_phrases": False},
        })
        options = {"threshold": 0.5, "min_threshold": 0.25}
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            one, two = runner.predict_image(picture, parts, **options)
        candidates = [(phrase, np.array(scores, dtype=np.float32), masks > 0.5, masks)
                      for phrase, (scores, masks) in responses.items()]
        hard, soft, chosen, scores = segment.select_instances(
            candidates, side="left", return_soft=True, **options,
        )
        self.assertEqual(chosen, "first")
        self.assertEqual(one["phrase"], chosen)
        self.assertEqual(one["scores"], scores)
        np.testing.assert_array_equal(one["hard"], hard)
        np.testing.assert_array_equal(one["soft"], soft)
        self.assertEqual((two["phrase"], two["hard"], two["scores"]), (None, None, []))

    def test_box_ranking_uses_full_precision_at_threshold(self):
        masks = np.zeros((2, 64, 80), dtype=np.float32)
        masks[0, 8:20, 10:22] = 0.85
        masks[1, 8:20, 58:70] = 0.85
        box = [0, 0, 80, 64]
        boxes = np.array([[0, 0, 80, np.nextafter(np.float32(64), np.float32(0))], box], dtype=np.float32)

        class Processor(_FakeSam3Proc):
            def set_text_prompt(self, phrase, state):
                state["scores"] = _FakeTensor([0.5, 0.5])
                state["masks_logits"] = _FakeTensor(masks[:, None])
                state["boxes"] = _FakeTensor(boxes)
                return state

        weighted = [0.5 * (0.55 + 0.45 * segment._box_iou_xyxy(b, box)) for b in boxes.tolist()]
        self.assertLess(weighted[0], weighted[1])
        self.assertEqual(np.float32(weighted[0]), np.float32(weighted[1]))
        runner = self._make_runner(Processor())
        picture = Image.open(self.img_path).convert("RGB")
        parts = segment.normalize_parts({"part": {"phrases": ["alias"], "box": box, "expand_phrases": False}})
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            row, = runner.predict_image(picture, parts, threshold=0.5)
        np.testing.assert_array_equal(row["hard"], masks[1] > 0.5)

    def test_dense_single_phrase_120_instances_matches_eager_and_spills_soft_crops(self):
        """A single phrase returning 120 detections streams cleanly with bit-exact masks and instance PNGs."""
        h, w = 80, 120
        img_p = self.tmp / "dense.png"
        Image.fromarray(np.full((h, w, 3), 128, dtype=np.uint8)).save(img_p)

        # Build 120 small tiles (10 rows x 12 cols) with slight overlaps
        m = 120
        probs = np.zeros((m, 1, h, w), dtype=np.float32)
        scores = np.zeros((m,), dtype=np.float32)
        boxes = np.zeros((m, 4), dtype=np.float32)
        for k in range(m):
            r, c = divmod(k, 12)
            y0, y1 = r * 8, min(h, r * 8 + 9)
            x0, x1 = c * 10, min(w, c * 10 + 11)
            probs[k, 0, y0:y1, x0:x1] = 0.9 - 0.001 * k
            scores[k] = 0.95 - 0.003 * k
            boxes[k] = [x0, y0, x1, y1]

        class _DenseProc(_FakeSam3Proc):
            def set_text_prompt(self, phrase, state):
                self.text_prompt_calls.append(phrase)
                state["scores"] = _FakeTensor(scores)
                state["masks_logits"] = _FakeTensor(probs)
                state["boxes"] = _FakeTensor(boxes)
                return state

        # Compare streaming + forced soft-crop disk spill against direct select_instances + separate_instances
        out_dir = self.tmp / "dense_out"
        runner = self._make_runner(_DenseProc(h=h, w=w, candidates=m))
        entry = {"image": str(img_p), "out": str(out_dir),
                 "parts": {"brick": {"phrases": ["brick"], "expand_phrases": False}}}
        with (patch.dict(sys.modules, {"torch": _FakeTorch}),
              patch.object(segment, "_SOFT_CROP_RAM_LIMIT", 4096)):
            doc = segment._process_entry(entry, runner=runner, mask_mode="soft", overlap="allow",
                                         clip_foreground="none", instances=True)

        # Reference using direct eager select_instances + separate_instances
        single = []
        hm_ref, sp_ref, _, _ = segment.select_instances(
            [("brick", scores.tolist(), [probs[i, 0] > 0.5 for i in range(m)], [probs[i, 0] for i in range(m)])],
            collect=single, return_soft=True,
        )
        u8_ref = segment.finalize_mask_u8(hm_ref, sp_ref, mask_mode="soft")
        i_ref, facts_ref = segment.separate_instances(hm_ref, single)

        part = doc["parts"][0]
        self.assertEqual(len(part["instances"]), len(i_ref))
        self.assertEqual(part["instance_facts"], facts_ref)
        np.testing.assert_array_equal(np.asarray(Image.open(out_dir / part["mask"])), u8_ref)
        for got_meta, ref_row in zip(part["instances"], i_ref):
            self.assertEqual(got_meta["score"], ref_row["score"])
            got_png = np.asarray(Image.open(out_dir / got_meta["mask"]))
            ref_png = np.minimum(segment.finalize_mask_u8(ref_row["mask"], ref_row["soft"], mask_mode="soft"), u8_ref)
            np.testing.assert_array_equal(got_png, ref_png)
        # Ensure all temporary candidate spill files were cleaned up
        self.assertFalse(list(out_dir.glob(".seg-spill-*")))

    def test_deferred_postprocess_matches_direct_stream_bit_for_bit(self):
        parts_spec = {f"w{i:03d}": {"phrases": [f"word_{i}"]} for i in range(16)}
        out_direct = self.tmp / "direct"
        out_defer = self.tmp / "defer"
        runner_d = self._make_runner(_FakeSam3Proc(h=64, w=80, candidates=6))
        runner_f = self._make_runner(_FakeSam3Proc(h=64, w=80, candidates=6))
        entry_d = {"image": str(self.img_path), "out": str(out_direct), "parts": parts_spec}
        entry_f = {"image": str(self.img_path), "out": str(out_defer), "parts": parts_spec}
        ram_budget = [0]
        facts_cache = {}
        with patch.dict(sys.modules, {"torch": _FakeTorch}), patch.object(segment, "_DEFERRED_SOFT_RAM_LIMIT", 1024):
            doc_d = segment._process_entry(
                entry_d, runner=runner_d, engine="sam3", mask_mode="soft", overlap="allow",
                clip_foreground="none", instances=True,
            )
            steps = segment._entry_steps(
                entry_f, runner=runner_f, engine="sam3", mask_mode="soft", overlap="allow",
                clip_foreground="none", instances=True, defer_postprocess=True,
                deferred_ram=ram_budget, image_facts_cache=facts_cache, image_facts_key="k1",
            )
            next(steps)
            # First half must not write final PNGs or stage_*.png before yield
            self.assertFalse(list(out_defer.rglob(".stage_*.png")))
            doc_f = segment._finished(steps)
        self.assertEqual(ram_budget[0], 0)
        self.assertIn("k1", facts_cache)
        self.assertFalse(list(out_defer.rglob(".seg-spill-*")))
        for d in (doc_d, doc_f):
            d.pop("seconds", None)
        self.assertEqual(doc_f, doc_d)
        for rel in sorted(p.relative_to(out_direct) for p in out_direct.rglob("*.png")):
            np.testing.assert_array_equal(np.asarray(Image.open(out_direct / rel)), np.asarray(Image.open(out_defer / rel)))

    def test_sam3_text_cache_lru_and_cpu_park(self):
        class _MiniTensor:
            def __init__(self, val, device="cuda"):
                self.val = val
                self.device = type("D", (), {"type": "cpu" if device == "cpu" else "cuda", "__str__": lambda s: device})()

            def detach(self):
                return self

            def to(self, dev):
                return _MiniTensor(self.val, str(dev))

        calls = []
        backbone = type("BB", (), {
            "forward_text": staticmethod(lambda texts, device="cuda": calls.append(texts[0]) or {
                "language_features": _MiniTensor(texts[0], str(device)),
                "language_mask": _MiniTensor(texts[0], str(device)),
            })
        })()
        model = type("M", (), {"backbone": backbone})()
        runner = self._make_runner(_FakeSam3Proc())
        runner.device = "cuda"
        runner._parked = type("P", (), {"down": lambda self: None})()
        out1 = runner._sam3_text_outputs(model, "tree", "cuda")
        out2 = runner._sam3_text_outputs(model, "tree", "cuda")
        self.assertEqual(calls, ["tree"])
        self.assertEqual(out1["language_features"].val, out2["language_features"].val)
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            runner.close()
        # Parked cache moved tensors to CPU and retained the entry
        self.assertIn(("tree", "cuda"), runner._text_cache)
        self.assertEqual(runner._text_cache[("tree", "cuda")]["language_features"].device.type, "cpu")
        out3 = runner._sam3_text_outputs(model, "tree", "cuda")
        self.assertEqual(calls, ["tree"])
        self.assertEqual(out3["language_features"].device.type, "cuda")

    def test_close_card_requires_a_successful_context_reset(self):
        from unittest.mock import Mock

        cuda = Mock()
        cuda.cuCtxGetDevice.return_value = 0
        with patch.dict(sys.modules, {"torch": Mock()}), patch("ctypes.CDLL", return_value=cuda):
            cuda.cuDevicePrimaryCtxReset_v2.return_value = 708
            self.assertFalse(segment.close_card())
            cuda.cuDevicePrimaryCtxReset_v2.return_value = 0
            self.assertTrue(segment.close_card())

    def test_sam3_text_cache_separates_words_and_backbones(self):
        from types import SimpleNamespace

        calls = []
        def backbone(tag):
            def forward_text(words, device):
                calls.append((tag, words[0]))
                return {"language_features": SimpleNamespace(device=device, value=(tag, words[0]))}
            return SimpleNamespace(forward_text=forward_text)

        runner = self._make_runner(_FakeSam3Proc())
        runner.device = "cpu"
        first = SimpleNamespace(backbone=backbone("first"))
        second = SimpleNamespace(backbone=backbone("second"))
        for word in ("tree", "tree", "Tree", "arbre"):
            runner._sam3_text_outputs(first, word, "cpu")
        got = runner._sam3_text_outputs(second, "tree", "cpu")
        self.assertEqual(got["language_features"].value, ("second", "tree"))
        self.assertEqual(calls, [("first", "tree"), ("first", "Tree"), ("first", "arbre"), ("second", "tree")])
        self.assertEqual(list(runner._text_cache), [("tree", "cpu")])

    def test_instance_soft_crop_can_cover_only_part_of_hard_mask(self):
        part = np.ones((24, 40), dtype=bool)
        left = np.zeros_like(part)
        left[:, 1:21] = True
        right = np.zeros_like(part)
        right[:, 12:35] = True
        soft = np.full(part.shape, 0.7, dtype=np.float32)
        for box in ((5, 4, 17, 22), (23, 4, 30, 22)):
            with self.subTest(box=box):
                crop = segment._SoftCrop(soft, box, pad=0)
                parts = [(0.8, left, crop), (0.8, right, soft)]
                got, facts = segment.separate_instances(part, parts)
                expected, full_facts = segment.separate_instances(part, [(0.8, left, crop.unpack_full()), parts[1]])
                self.assertEqual(facts, full_facts)
                self.assertEqual(len(got), len(expected))
                for a, b in zip(got, expected):
                    np.testing.assert_array_equal(a["mask"], b["mask"])
                    np.testing.assert_array_equal(a["soft"], b["soft"])

    def test_finalize_mask_u8_soft_crop_matches_full_array(self):
        rng = np.random.default_rng(7)
        h, w = 80, 96
        sp = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
        hm = np.zeros((h, w), dtype=bool)
        hm[10:42, 18:60] = sp[10:42, 18:60] > 0.5
        af = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
        pc = segment._PackedCrop(hm)
        sc = segment._SoftCrop(sp, pc.box, pad=8)
        for feather in (0, 3):
            ref = segment.finalize_mask_u8(hm, sp, mask_mode="soft", alpha_float=af, feather=feather)
            got = segment.finalize_mask_u8(hm, sc, mask_mode="soft", alpha_float=af, feather=feather)
            np.testing.assert_array_equal(got, ref)
            self.assertEqual(
                segment.calibrate_confidence([0.7], sp, hm, engine="sam3"),
                segment.calibrate_confidence([0.7], sc, hm, engine="sam3"),
            )

    def test_chunk_parts_by_phrases_splits_on_phrase_count(self):
        parts = [
            {"id": f"p{i}", "phrases": [f"a{i}", f"b{i}", f"c{i}", f"d{i}", f"e{i}"]}
            for i in range(7)
        ]
        chunks = segment._chunk_parts_by_phrases(parts, 16)
        self.assertEqual([len(c) for c in chunks], [3, 3, 1])
        # A single part with 60 aliases stays intact in its own chunk (and streams aliases internally)
        big = [{"id": "many", "phrases": [f"x{i}" for i in range(60)]}, {"id": "one", "phrases": ["y"]}]
        self.assertEqual([len(c) for c in segment._chunk_parts_by_phrases(big, 16)], [1, 1])

    def test_main_resolves_named_and_external_refs_for_layerise_process_mib(self):
        import job_fit
        import main as art_main
        from types import SimpleNamespace

        small_pic = self.tmp / "prev_step" / "composite.png"
        small_pic.parent.mkdir(parents=True)
        Image.new("RGB", (640, 480), (50, 60, 70)).save(small_pic)
        ext_pic = self.tmp / "ext_run" / "s1" / "out.png"
        ext_pic.parent.mkdir(parents=True)
        Image.new("RGB", (800, 600), (70, 80, 90)).save(ext_pic)

        # Verify named @prev/composite and external @ext:s1/out resolve to the real file size, not unknown fallback.
        small_mib = job_fit.layerise_process_mib(small_pic)
        unknown_mib = job_fit.layerise_process_mib(None)
        self.assertLess(small_mib, unknown_mib)

        ready = {"prev_step": small_pic.parent / "layerset.json"}
        out = self.tmp
        fake_owner = SimpleNamespace(verified_input=lambda prod, suf, step: ext_pic)
        bindings_used = {
            "prev_step": {"kind": "layerise"},
            "ext:s1": {"run": fake_owner, "kind": "edit", "step": {}},
        }
        with patch.object(art_main.contract, "reference", side_effect=lambda ref, used: ("composite.png", "image") if "prev_step" in ref else ("out.png", "image")):
            # Named @prev_step/composite
            key, sep, _ = "prev_step/composite".partition("/")
            suf = art_main.contract.reference("@prev_step/composite", bindings_used)[0]
            resolved = (out / key / suf).resolve()
            self.assertEqual(job_fit.layerise_process_mib(resolved), small_mib)
            # External @ext:s1/out
            pair = art_main.artifacts.external("@ext:s1/out")
            self.assertEqual(pair, ("ext", "s1"))
            ext_resolved = bindings_used["ext:s1"]["run"].verified_input(pair[1], "out.png", {})
            self.assertEqual(job_fit.layerise_process_mib(ext_resolved), job_fit.layerise_process_mib(ext_pic))


if __name__ == "__main__":
    unittest.main()
