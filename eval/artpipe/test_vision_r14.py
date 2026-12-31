"""Tests for the round-14 vision study helpers (no network, no model)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import vision_r14 as V  # noqa: E402
import vision_r14_label as L  # noqa: E402
import vision_r14_requests as Q  # noqa: E402
import vision_r14_score as S  # noqa: E402
import vision_r14_set as ST  # noqa: E402


class VisionR14Tests(unittest.TestCase):
    def test_clean_prompt_strips_weights_loras_and_quality_tags(self):
        raw = "score_9, score_8_up, BREAK,\n1 fox, (long tail:1.3), [red fur], <lora:foxy:0.6> masterpiece, watercolour"
        out = V.clean_prompt(raw)
        assert "score" not in out and "lora" not in out and ":1.3" not in out and "masterpiece" not in out
        assert "long tail" in out and "red fur" in out and "watercolour" in out

    def test_context_prompt_looks_before_it_compares(self):
        p = V.typed_context("a kettle with one spout", "kettle, watercolour")
        assert p.index("Step 1, look first") < p.index("Step 2, then compare") < p.index("What was asked for: a kettle")
        assert "wrong_element" in p and "Reply with JSON only" in p
        assert "Generation prompt" not in V.typed_context("same", "same")      # identical prompt is not repeated

    def test_crop_prompt_mentions_crop_edges(self):
        p = V.typed_crop("the person")
        assert "Image 2 is a zoomed full-resolution crop" in p and "cut by the crop edge" in p and "wrong_element" not in p

    def test_busy_windows_follow_priority_and_do_not_stack(self):
        t = [[1.0 if (i >= 4 and j < 4) else 0.0 for j in range(8)] for i in range(8)]
        w = V.busy_windows(t, 3)
        assert w[0] == [0.0, 0.5, 0.5, 1.0] and len(w) == 3
        from vision_findings import iou
        assert all(iou(a, b) <= 0.25 for k, a in enumerate(w) for b in w[k + 1:])

    def test_figure_budget_splits_large_figures_to_reach_budget(self):
        big = [{"label": "animal", "box": [0.1, 0.05, 0.9, 0.95], "score": 0.9}]
        assert len(V.figure_budget(big, 1)) == 1 and len(V.figure_budget(big, 3)) == 3
        assert all(c["part"] for c in V.figure_budget(big, 2))
        assert V.figure_budget([], 3) == []
        two = [{"label": "person", "box": [0.1, 0.3, 0.3, 0.6], "score": 0.9}, {"label": "person", "box": [0.6, 0.3, 0.8, 0.6], "score": 0.8}]
        assert [c.get("part", False) for c in V.figure_budget(two, 2)] == [False, False]

    def test_native_tiles_fit_the_pixel_cap(self):
        assert V.native_tiles(832, 1216, 2.1) == [[0.0, 0.0, 1.0, 1.0]]
        for w, h, cap in ((2048, 2048, 3.6), (1536, 2304, 2.1), (4000, 6000, 3.6)):
            tiles = V.native_tiles(w, h, cap)
            assert len(tiles) in (2, 4)
            if len(tiles) == 2:
                assert all((t[2] - t[0]) * w * (t[3] - t[1]) * h <= cap * 1e6 for t in tiles)

    def test_native_side_never_upsamples(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            small, big = Path(d) / "s.png", Path(d) / "b.png"
            Image.new("RGB", (800, 1200)).save(small)
            Image.new("RGB", (3000, 3000)).save(big)
            assert Q.native_side(str(small), "qwen4") == 1200
            s = Q.native_side(str(big), "qwen3-vl-4b")
            assert s * s <= 2.1e6 + 3000 and s < 3000

    def test_safe_prompt_filter(self):
        assert ST.safe_prompt("a fox in a forest, watercolour")
        assert not ST.safe_prompt("1girl, bikini, beach")
        assert not ST.safe_prompt("")

    def test_label_diff_agrees_on_matching_boxes_and_flags_disputes(self):
        with tempfile.TemporaryDirectory() as d:
            ld = Path(d)
            (ld / "A").mkdir(); (ld / "B").mkdir()
            fa = {"box": [0.1, 0.1, 0.3, 0.3], "type": "hands", "severity": "major", "note": "six fingers"}
            fb = {"box": [0.12, 0.1, 0.32, 0.31], "type": "hands", "severity": "major", "note": "extra finger"}
            (ld / "A" / "b00.json").write_text(json.dumps({"items": [{"id": "x", "verdict": "flawed", "flaws": [fa]},
                                                                      {"id": "y", "verdict": "flawed", "flaws": [fa]}]}))
            (ld / "B" / "b00.json").write_text(json.dumps({"items": [{"id": "x", "verdict": "flawed", "flaws": [fb]},
                                                                      {"id": "y", "verdict": "clean", "flaws": []}]}))
            r = L.diff(ld)
            assert r == {"agreed": 1, "disputed": 1, "missing": 0}
            d2 = json.loads((ld / "diff.json").read_text())
            assert d2["agreed"]["x"]["flaws"][0]["box"] == [0.11, 0.1, 0.31, 0.305]

    def test_split_is_stratified_and_disjoint(self):
        rows = [{"id": f"i{k}", "source": "gen" if k % 2 else "liked", "flaws": [{"severity": "major"}] if k % 3 == 0 else []} for k in range(40)]
        sp = L.split_ids(rows)
        assert not set(sp["dev"]) & set(sp["test"]) and len(sp["dev"]) + len(sp["test"]) == 40
        assert 15 <= len(sp["test"]) <= 25

    def test_auto_cues_share_stems_and_skip_text(self):
        assert L.auto_cues({"type": "parts", "note_a": "The kettle has two spouts", "note_b": "two spouts on the kettle"}) == [["kettl", "spout"]]
        assert L.auto_cues({"type": "text", "note_a": "garbled", "note_b": "garbled"}) is None
        assert L.auto_cues({"type": "hands", "note_a": "six fingers", "note_b": "a malformed palm"}) is None

    def test_freeze_split_never_moves_placed_ids(self):
        rows = [{"id": f"i{k}", "source": "gen", "flaws": []} for k in range(40)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "split.json"
            first = L.freeze_split(rows[:20], p)
            p.write_text(json.dumps(first))
            both = L.freeze_split(rows, p)
            assert set(first["dev"]) <= set(both["dev"]) and set(first["test"]) <= set(both["test"])
            assert len(both["dev"]) + len(both["test"]) == 40 and not set(both["dev"]) & set(both["test"])

    def test_score_union_vote_and_evidence(self):
        rows = [{"id": "a", "flaws": [{"type": "parts", "severity": "major", "region": [0.4, 0.4, 0.6, 0.6], "class": "structural", "cues": [["spout"]]}]},
                {"id": "b", "flaws": []}]
        good = {"kind": "merged_or_duplicated_parts", "box": [0.42, 0.41, 0.58, 0.6], "evidence": "the kettle has two spouts", "severity": 3}
        wrong = dict(good, evidence="watercolour smear")
        false = {"kind": "artifact", "box": [0.1, 0.1, 0.2, 0.2], "evidence": "stray mark", "severity": 1}
        run1 = {"a": [{"findings": [good], "secs": 2.0, "variant": "orig"}], "b": [{"findings": [false], "secs": 1.0, "variant": "orig"}]}
        run2 = {"a": [{"findings": [wrong], "secs": 2.0, "variant": "orig"}], "b": [{"findings": [], "secs": 1.0, "variant": "orig"}]}
        s = S.score(rows, [run1])
        assert s["caught"]["k"] == 1 and s["clean_flagged"]["k"] == 1 and s["false_per_clean"] == 1.0
        assert S.score(rows, [run2])["caught"]["k"] == 0                 # place and kind without the evidence do not count
        v = S.score(rows, [run1, run2], vote=2)
        assert v["clean_flagged"]["k"] == 0 and v["caught"]["k"] == 1     # 2 looks agree on the place of the real flaw only
        assert S.score(rows, [run1], min_sev=2)["clean_flagged"]["k"] == 0
        twice = {"a": run1["a"], "b": [{"findings": [false, false], "secs": 1.0, "variant": "s1"}, {"findings": [false], "secs": 1.0, "variant": "s2"}]}
        t = S.score(rows, [twice])
        assert t["false_per_clean"] == 3.0 and t["false_places_per_clean"] == 1.0   # one wrong spot reported 3 times is one place

    def test_wilson_interval(self):
        lo, hi = S.wilson(5, 10)
        assert 0.2 < lo < 0.5 < hi < 0.8 and S.wilson(0, 0) == (0.0, 0.0)


class JudgeTests(unittest.TestCase):
    def test_p_yes_reads_first_answer_token_and_falls_back_to_word(self):
        import math
        import vision_r14_judge as J
        ch = {"message": {"content": "Yes"}, "logprobs": {"content": [{"token": "Yes", "logprob": math.log(0.6),
              "top_logprobs": [{"token": "Yes", "logprob": math.log(0.6)}, {"token": "No", "logprob": math.log(0.2)},
                               {"token": "Maybe", "logprob": math.log(0.2)}]}]}}
        p, w = J.p_yes(ch)
        assert abs(p - 0.75) < 1e-9 and w == "yes"
        assert J.p_yes({"message": {"content": "No."}}) == (0.0, "no")
        assert J.p_yes({"message": {"content": "unclear"}})[0] is None

    def test_pad_min_grows_small_boxes_and_clamps(self):
        import vision_r14_judge as J
        b = J.pad_min([0.5, 0.5, 0.51, 0.51])
        assert abs((b[2] - b[0]) - 0.15) < 1e-3 and abs((b[3] - b[1]) - 0.15) < 1e-3
        assert J.pad_min([0.0, 0.0, 0.02, 0.02])[:2] == [0.0, 0.0]

    def test_as_run_keeps_every_id_and_filters_by_threshold(self):
        import vision_r14_judge as J
        f = {"kind": "hands", "box": [0, 0, 1, 1], "evidence": "x", "severity": "major"}
        judged = [{"item": "a", "finding": f, "p_yes": 0.9, "secs": 1.0}, {"item": "a", "finding": f, "p_yes": 0.01, "secs": 1.0},
                  {"item": "b", "finding": f, "p_yes": None, "secs": 1.0}]
        rows = [json.loads(x) for x in Path(J.as_run(judged, 0.05, ["a", "b", "c"])).read_text().splitlines()]
        got = {r["item"]: len(r["findings"]) for r in rows}
        assert got == {"a": 1, "b": 1, "c": 0}


class LeanTests(unittest.TestCase):
    def test_lean_batch_waits_for_every_reply_then_maps_severity(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td); (d / "batches").mkdir(); (d / "B_lean").mkdir(); (d / "B").mkdir()
            (d / "batches" / "b05.json").write_text(json.dumps([{"id": "x"}, {"id": "y"}]))
            (d / "B_lean" / "x.json").write_text('```json\n{"flaws": [{"box": [0, 0, 1, 1], "type": "hands", "severity": 2, "evidence": "e"}]}\n```')
            assert L.lean_batch(d, "b05")["ready"] is False
            (d / "B_lean" / "y.json").write_text('{"flaws": [], "unsafe": true}')
            assert L.lean_batch(d, "b05")["flawed"] == 1
            items = json.loads((d / "B" / "b05.json").read_text())["items"]
            assert items[0]["flaws"][0]["severity"] == "major" and items[1].get("unsafe") and items[1]["verdict"] == "clean"


class ServeTests(unittest.TestCase):
    def test_vk_device_picks_nvidia_by_name(self):
        import os
        import vision_r14_serve as SV
        os.environ.pop("R14_VK_DEVICE", None)
        lst = "Available devices:\n  Vulkan0: AMD Integrated GPU (49152 MiB)\n  Vulkan1: NVIDIA Discrete GPU (16384 MiB)\n"
        assert SV.vk_device(lst) == "1"
        assert SV.vk_device(lst.replace("Vulkan0: AMD", "Vulkan9: AMD").replace("Vulkan1: NVIDIA", "Vulkan0: NVIDIA")) == "0"


class VoteExampleTests(unittest.TestCase):
    def test_vote_and_examples_requests(self):
        rows = [{"id": "a", "path": "/x/a.png"}]
        v = Q.vote_requests(rows, 3, "")
        assert [r["variant"] for r in v] == ["s1", "s2", "s3"] and len({r["seed"] for r in v}) == 3 and len({r["rid"] for r in v}) == 3
        ex = [{"path": "/x/e1.png", "findings": [{"kind": "lettering", "evidence": "reads SHWHA", "box": [1, 2, 3, 4]}]},
              {"path": "/x/e2.png", "why": "style"}]
        r = Q.examples_requests(rows, ex, "")[0]
        assert r["images"][0]["path"] == "/x/a.png" and len(r["images"]) == 3 and "Image 2: lettering" in r["prompt"]
        assert r["prompt"].index("Image 3: no irregularities") < r["prompt"].index("If you find nothing")


if __name__ == "__main__":
    unittest.main()
