"""Tests for the round-13 vision study helpers (no network, no model)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import vision_r13 as V  # noqa: E402
import vision_r13_ask as A  # noqa: E402
import vision_r13_civ as C  # noqa: E402
import vision_r13_score as S  # noqa: E402
import vision_r13_gen as G  # noqa: E402
import vision_r13_variants as VV  # noqa: E402
import vision_r13_prompts as P  # noqa: E402
import vision_r13_agree as AG  # noqa: E402
import vision_r13_repeat as RP  # noqa: E402
import vision_r13_maps as MP  # noqa: E402



class VisionR13Tests(unittest.TestCase):
    def test_to_whole_maps_crop_and_mirror(self):
        # a finding in image 2, a crop of the right half, flipped left-right
        regions = [[0, 0, 1, 1], [0.5, 0.0, 1.0, 0.5]]
        f = {"image": 2, "box": [0, 0, 500, 1000]}           # left half of the mirrored crop = right half of the crop
        assert A.to_whole(f, regions, [False, True]) == [0.75, 0.0, 1.0, 0.5]
        assert A.to_whole({"image": 1, "box": [100, 200, 300, 400]}, regions, [False, False]) == [0.1, 0.2, 0.3, 0.4]
        assert A.to_whole({"image": 3, "box": [0, 0, 1, 1]}, regions, [False, False]) is None

    def test_finding_hits_needs_kind_and_place(self):
        flaw = {"type": "hands", "region": [0.4, 0.5, 0.5, 0.6]}
        assert V.finding_hits({"kind": "hands_fingers", "box": [0.42, 0.52, 0.48, 0.58]}, flaw)
        assert not V.finding_hits({"kind": "lettering", "box": [0.42, 0.52, 0.48, 0.58]}, flaw)
        assert not V.finding_hits({"kind": "hands_fingers", "box": [0.0, 0.0, 0.1, 0.1]}, flaw)
        cued = {"type": "parts", "region": [0.4, 0.5, 0.5, 0.6], "cues": [["wheel", "tire"], ["attach", "float"]]}
        box = [0.42, 0.52, 0.48, 0.58]
        assert V.finding_hits({"kind": "merged_or_duplicated_parts", "box": box, "evidence": "the front wheel floats free"}, cued)
        assert not V.finding_hits({"kind": "merged_or_duplicated_parts", "box": box, "evidence": "uneven halftone on the tire"}, cued)
        assert V.finding_hits({"kind": "merged_or_duplicated_parts", "box": box, "evidence": "uneven halftone"}, cued, evidence=False)
        txt = {"type": "text", "region": [0.4, 0.5, 0.5, 0.6]}
        assert not V.finding_hits({"kind": "artifact", "box": box, "evidence": "watercolour smears"}, txt)
        assert V.finding_hits({"kind": "artifact", "box": box, "evidence": "garbled label"}, txt)
        assert not V.finding_hits({"kind": "hands_fingers", "box": None}, flaw)
        assert V.finding_hits({"kind": "lettering", "box": [0.42, 0.52, 0.48, 0.58]}, flaw, loose_kind=True)

    def test_parse_any_variants(self):
        assert V.parse_any('```json\n[]\n```') == {"findings": []}
        assert V.parse_any('<think>x</think>{"findings": [{"kind": "face"}]}')["findings"][0]["kind"] == "face"
        assert V.parse_any("no json here") is None

    def test_endpoint_reads_key_by_path(self):
        tmp_path = Path(tempfile.mkdtemp())
        key = tmp_path / "k.json"; key.write_text(json.dumps({"auth": {"key": "abc"}}))
        env = tmp_path / "e.env"; env.write_text(f"ARTPIPE_VLM_URL=http://x/v1\nARTPIPE_VLM_MODEL=m\nARTPIPE_VLM_KEY_FILE={key}\nARTPIPE_VLM_KEY_PATH=auth.key\n")
        ep = V.endpoint(env)
        assert ep == {"url": "http://x/v1", "model": "m", "key": "abc"}

    def test_neutral_prompt_keeps_r12_wording(self):
        p = V.neutral_prompt("")
        assert "- missing_element" not in p and "hands_fingers" in p and p.startswith("Inspect the picture closely. Image 1 shows the whole picture.")
        assert "- missing_element" in V.neutral_prompt("a cat")
        assert "image 2 is a crop" in V.neutral_prompt("", ["image 2 is a crop"])

    def test_civ_comment_flagging_and_slim(self):
        assert "hands" in C.flag_comment("the hand has six fingers, weird")
        assert C.flag_comment("Lovely hands!") == []                       # no critique cue
        doc = {"result": {"data": {"json": {"comments": [{"id": 1, "content": "<p>nice &amp; <b>odd</b> legs though</p>", "reactionCount": 2, "user": {"id": 9}},
                                                         {"id": 2, "content": "x", "deleted": True}]}}}}
        assert C.slim(doc) == [{"id": 1, "parent": None, "text": "nice & odd legs though", "reactions": 2, "user": 9}]

    def test_score_r12_counts(self):
        lab = {"a": [{"dim": "anatomy", "box": [0.1, 0.1, 0.2, 0.2], "sev": "major", "kind": "hands"}], "b": []}
        run = {"a": {"findings": [{"kind": "hands_fingers", "box": [0.12, 0.12, 0.18, 0.18]}], "secs": 2.0},
               "b": {"findings": [{"kind": "artifact", "box": [0.5, 0.5, 0.6, 0.6]}, {"kind": "missing_element", "box": None}], "secs": 4.0}}
        s = S.score_r12(lab, run)
        assert s["major_recall"] == 1.0 and s["clean_flagged"] == 1.0 and s["false_per_clean"] == 1.0 and s["secs_median"] == 3.0

    def test_score_set_original_and_variants(self):
        rows = [{"id": "x", "role": "flawed", "flaws": [{"type": "text", "severity": "major", "region": [0.1, 0.1, 0.3, 0.2]}]},
                {"id": "c", "role": "clean", "flaws": []}]
        run = {"x": {"findings": []}, "x@zoom": {"findings": [{"kind": "lettering", "box": [0.12, 0.11, 0.2, 0.19], "evidence": "garbled letters"}]}, "c": {"findings": []}}
        r = S.score_set(rows, {"m": run})["m"]
        assert r["found_on_original"] == 0 and r["found_on_any"] == 1 and r["clean_flagged"] == 0

    def test_gen_steps_change_one_thing_each(self):
        it = {"id": "x", "recipe": {"seed": 5, "job_step": {"id": "x", "kind": "image", "engine": "klein",
              "prompt": "a cat.", "references": ["r.png"], "width": 832, "height": 1216, "seed": 5}}}
        s = {d["id"].split("__")[1]: d for d in G.gen_steps(it, "out/x.png")}
        assert s["g_seed"]["seed"] == 1005 and s["g_seed"]["prompt"] == "a cat."
        assert s["g_prompt"]["seed"] == 5 and s["g_prompt"]["prompt"] == "a cat." + G.PROMPT_TAIL
        assert s["g_size"]["height"] == 1152 and s["g_size"]["width"] == 832
        assert s["g_i2i"]["kind"] == "repair" and s["g_i2i"]["input"] == "out/x.png" and s["g_i2i"]["denoise"] == 0.3
        assert all(d["references"] == ["r.png"] for k, d in s.items() if k != "g_i2i")
        it2 = {"id": "y", "recipe": {"job_step": {"kind": "image", "prompt": "p", "size": [896, 1152], "seed": 17}}}
        s2 = {d["id"].split("__")[1]: d for d in G.gen_steps(it2, "y.png")}
        assert s2["g_size"]["width"] == 896 and s2["g_size"]["height"] == 1088 and "size" not in s2["g_seed"]

    def test_variant_geometry(self):
        c = VV.flaw_crop([0.4, 0.4, 0.5, 0.5], 1000, 1000)
        assert VV.inside([0.4, 0.4, 0.5, 0.5], c) == 1.0
        assert c[2] - c[0] >= 0.25 - 1e-9

    def test_score_variant_presence_and_verdicts(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.jsonl"
            f = {"kind": "lettering", "box": [0.1, 0.1, 0.2, 0.2], "evidence": "misspelt word"}
            p.write_text("\n".join(json.dumps(r) for r in [
                {"item": "a", "variant": "orig", "findings": []},
                {"item": "a", "variant": "tile_1", "findings": [f]},
                {"item": "a", "variant": "tile_2", "findings": [f]},
                {"item": "a", "variant": "g_seed", "findings": [{"kind": "lettering", "box": [0.7, 0.7, 0.8, 0.8], "evidence": "garbled sign text"}]},
                {"item": "c", "variant": "orig", "findings": [f]},
                {"item": "c", "variant": "grey", "findings": []}]))
            run = S.read_run(p)
            assert set(run) == {"a", "a@tile_1", "a@tile_2", "a@g_seed", "c", "c@grey"}
            rows = [{"id": "a", "role": "flawed", "flaws": [{"type": "text", "severity": "major", "region": [0.1, 0.1, 0.2, 0.2]}]},
                    {"id": "c", "role": "clean", "flaws": []}]
            pres = S.presence([{"item": "a", "variant": "tile_1", "kind": "deterministic", "flaws": [{"in_view": 1.0}]},
                               {"item": "a", "variant": "tile_2", "kind": "deterministic", "flaws": [{"in_view": 0.1}]}])
            pres["a"]["g_seed"] = [{"status": "moved", "region": [0.7, 0.7, 0.8, 0.8]}]
            r = S.score_set(rows, {"m": run}, pres)["m"]
            hits = r["per_flaw"][0]["hits"]
            assert hits == {"orig": False, "tile_1": True, "g_seed": True}
            assert r["found_on_any_variant_only"] == 1 and r["clean_flagged"] == 1
            assert r["clean_by_variant"]["grey"] == {"flagged": 0, "n": 1, "false_per_clean": 0.0}

    def test_prompts_split_and_hints(self):
        rows = [{"id": f"f{i}", "role": "flawed", "flaws": [{"type": "text" if i % 2 else "hands", "region": [0, 0, .1, .1]}]} for i in range(8)]
        rows += [{"id": f"c{i}", "role": "clean", "flaws": []} for i in range(4)]
        s = P.split(rows)
        assert len(s["dev"]) == 6 and len(s["test"]) == 6 and not set(s["dev"]) & set(s["test"])
        assert "box [0, 0, 100, 100]" in P.region_prompt([0, 0, .1, .1])
        assert "kind (a name from the list)" in P.PROMPTS["typed"] and "{notes}" not in P.PROMPTS["typed"]

    def test_agree_cluster_and_vote(self):
        f = lambda b, ev="garbled letters": {"kind": "lettering", "box": b, "evidence": ev}  # noqa: E731
        looks = [{"model": "m", "item": "a", "variant": v, "prompt": "neutral", "findings": [f([0.1, 0.1, 0.2, 0.2])]} for v in ("orig", "grey", "small")]
        looks += [{"model": "m", "item": "c", "variant": "orig", "prompt": "neutral", "findings": [f([0.5, 0.5, 0.6, 0.6], "odd hand")]},
                  {"model": "m", "item": "c", "variant": "grey", "prompt": "neutral", "findings": []}]
        rows = [{"id": "a", "role": "flawed", "flaws": [{"type": "text", "region": [0.1, 0.1, 0.2, 0.2], "class": "text"}]},
                {"id": "c", "role": "clean", "flaws": []}]
        r = AG.evaluate(rows, looks, lambda lk: lk["variant"], thresholds=(1, 2, 4))["by_threshold"]
        assert r["1"]["caught"] == 1 and r["1"]["clean_flagged"] == "1/1"
        assert r["2"]["caught"] == 1 and r["2"]["clean_flagged"] == "0/1"
        assert r["4"]["caught"] == 0
        assert len(AG.select(looks + [{"model": "m", "item": "a", "variant": "zoom_f0", "prompt": "neutral", "findings": []}], blind_only=True)) == 5
        # the search picks on dev and reports on test: grey alone (fewest views) catches a's flaw and keeps clean c
        # unflagged; small alone never looked at c, so it cannot be judged and is skipped
        s = AG.search(rows, looks, ["orig", "grey", "small"], {"a", "c"}, {"a", "c"}, max_clean=0.0)
        assert s["pick"]["views"] == ["grey"] and s["test"]["caught"] == 1 and s["test"]["clean_flagged"] == "0/1"
        assert AG.search(rows, looks[3:4], ["orig"], {"c"}, {"c"}, max_clean=0.0)["pick"] is None

    def test_confirm_score_keeps_and_removes(self):
        rows = [{"id": "a", "role": "flawed", "flaws": [{"type": "text", "region": [0.1, 0.1, 0.2, 0.2], "class": "text"}]},
                {"id": "c", "role": "clean", "flaws": []}]
        good = {"kind": "lettering", "box": [0.1, 0.1, 0.2, 0.2], "evidence": "garbled letters"}
        bad = {"kind": "hands_fingers", "box": [0.5, 0.5, 0.6, 0.6], "evidence": "odd hand"}
        req = [{"rid": "1", "item": "a", "proposal": {"prompt": "neutral", "finding": good}},
               {"rid": "2", "item": "c", "proposal": {"prompt": "neutral", "finding": bad}},
               {"rid": "3", "item": "a", "proposal": {"prompt": "neutral", "finding": bad}}]
        ans = [{"rid": "1", "findings": [good]}, {"rid": "2", "findings": []}, {"rid": "3", "findings": [bad]}]
        r = AG.confirm_score(rows, req, ans)["neutral"]
        assert r["flaws_caught_after"] == 1 and r["true_proposals_kept"] == "1/1"
        assert r["false_proposals_removed"] == "1/2" and r["clean_flagged_before"] == "1/1" and r["clean_flagged_after"] == "0/1"

    def test_ask_crops_flagged_regions(self):
        from PIL import Image
        im = Image.new("RGB", (100, 50))
        assert A.crop_region(im, [0.5, 0.2, 1.0, 0.6]).size == (50, 20)

    def test_sharp_view_keeps_size_and_raises_local_contrast(self):
        from PIL import Image
        im = Image.new("RGB", (64, 32), (120, 120, 120))
        im.paste((136, 136, 136), (32, 0, 64, 32))
        out = VV.sharp_view(im)
        assert out.size == im.size
        a, b = out.getpixel((31, 16))[0], out.getpixel((32, 16))[0]
        assert b - a > 16

    def test_repeat_wilson_and_stage2(self):
        lo, hi = RP.wilson(5, 20)
        assert 0.1 < lo < 0.25 < hi < 0.5
        per = [{"item": "a", "role": "flawed", "flaws": [{"rate": 0.2}], "flag_rate": 0.5},
               {"item": "b", "role": "flawed", "flaws": [{"rate": 0.9}], "flag_rate": 1.0},
               {"item": "c", "role": "clean", "flaws": [], "flag_rate": 0.1}]
        assert RP.stage2(per) == ["a", "c"]


    def test_enh_requests_pairs_on_hot_regions(self):
        hot = [[0.0] * 8 for _ in range(8)]
        hot[2][5] = 1.0  # one hot tile: row 2, column 5
        rows = [{"id": "a", "path": "a.png", "role": "flawed", "flaws": []}]
        r = MP.enh_requests(rows, {"a": "a_up.png"}, {"a": {"m": hot}}, "m", frac=1 / 64)
        assert [q["variant"] for q in r] == ["e_up2x", "e_up2x", "pair_up2x0"]
        box = r[2]["images"][0]["region"]
        assert box[0] < 5 / 8 < box[2] and box[1] < 2 / 8 < box[3] and r[2]["images"][1]["path"] == "a_up.png"
        assert all(im["crop"] for im in r[2]["images"])  # the runner must cut the region, the files are whole images
        r = MP.enh_requests(rows, {"a": "a_sde.png"}, {"a": {"m": hot}}, "m", frac=1 / 64, tag="sde40", whole=False)
        assert [q["rid"] for q in r] == ["a:pair_sde400:diff"]


if __name__ == '__main__':
    unittest.main()
