"""Gap corpus collector: the Civitai content filter is opt-in, as for every Civitai query (offline)."""
from collections import Counter
import io
import json
import os
from pathlib import Path
import tempfile
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import gap_corpus


def item(**extra):
    row = {"id": 7, "type": "image", "url": "https://image.civitai.com/x/7.png", "width": 512, "height": 768,
           "nsfwLevel": "None", "stats": {"likeCount": 3, "heartCount": 1}, "meta": {"prompt": "a lighthouse on a cliff"}}
    return {**row, **extra}


class GapCorpusFilterTests(unittest.TestCase):
    def test_rating_and_explicit_screens_follow_the_opt_in(self):
        for rated in (item(nsfwLevel="Mature"), item(nsfw=True), item(browsingLevel=4),
                      item(meta={"prompt": "nude figure study by a lighthouse"})):
            with self.subTest(rated=rated):
                self.assertIsNone(gap_corpus._clean(rated, True))
                self.assertEqual(gap_corpus._clean(rated, False)["id"], 7)
        self.assertEqual(gap_corpus._clean(item(), True)["weight"], 4.0)

    def test_minor_and_text_only_screens_always_apply(self):
        for sfw in (True, False):
            with self.subTest(sfw=sfw):
                self.assertIsNone(gap_corpus._clean(item(meta={"prompt": "a little girl on a cliff"}), sfw))
                self.assertIsNone(gap_corpus._clean(item(meta={"prompt": "short"}), sfw))

    def test_queries_ask_for_rated_safe_items_only_with_the_filter(self):
        for sfw, expected in ((True, {"nsfw": "None"}), (False, {})):
            api = mock.Mock()
            api.get.return_value = {"items": [], "metadata": {}}
            gap_corpus._stream(api, {"period": "Year"}, {"stream": "s"}, 10, {}, Counter(), sfw)
            endpoint, params = api.get.call_args.args
            self.assertEqual(endpoint, "/api/v1/images")
            self.assertEqual(params, {"limit": 100, "sort": "Most Reactions", "withMeta": True, "period": "Year", **expected})

    def test_key_is_used_only_for_rated_safe_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            key_file = root / "key"
            key_file.write_text("test-key\n")
            seen = {}

            def fake_api(_root, key="", **kw):
                seen["key"] = key
                raise SystemExit(0)

            with mock.patch.dict("os.environ", {"ARTPIPE_CIVITAI_KEY_FILE": str(key_file)}), \
                    mock.patch.object(gap_corpus, "Api", fake_api):
                for sfw, expected in ((None, ""), (False, ""), (True, "test-key")):
                    args = mock.Mock(lane="safe", sfw=sfw, reuse_api=None)
                    with self.assertRaises(SystemExit):
                        gap_corpus.cmd_pool(root, args)
                    self.assertEqual(seen["key"], expected, sfw)

    def test_stream_filters_the_weight_floor_and_tracks_unique_membership(self):
        api = mock.Mock()
        api.get.return_value = {"items": [item(), item(id=8, stats={"likeCount": 100})], "metadata": {}}
        out = {}
        for stream in ("month", "month", "year"):
            gap_corpus._stream(api, {}, {"stream": stream}, 10, out, Counter(), True, min_weight=100)
        self.assertEqual(list(out), [8])
        self.assertEqual(out[8]["streams"], ["month", "year"])

    def test_image_tag_stream_requires_the_tag_in_returned_metadata(self):
        api = mock.Mock()
        api.get.return_value = {"items": [
            item(id=8, baseModel="SDXL 1.0", tags=[{"id": 41, "name": "abstract"}]),
            item(id=9, tags=[{"id": 42, "name": "fantasy"}]),
        ], "metadata": {}}
        out = {}
        gap_corpus._stream(api, {"tags": 41, "withTags": True}, {"stream": "image-tag:abstract"},
                           10, out, Counter(), True, page_size=200)
        self.assertEqual(list(out), [8])
        self.assertEqual(out[8]["family"], "SDXL 1.0")
        self.assertEqual(api.get.call_args.args[1]["limit"], 200)

    def test_consistent_direct_tags_label_an_otherwise_unlabelled_style(self):
        row = {"prompt": "a lighthouse on a cliff", "streams": ["image-tag:pixel_art:38:AllTime"]}
        gap_corpus.label_row(row)
        self.assertEqual(row["style"], "pixel_art")
        row["streams"].append("image-tag:watercolor:205:AllTime")
        gap_corpus.label_row(row)
        self.assertEqual(row["style"], "unlabelled")

    def test_preferred_verified_medium_overrides_a_generic_prompt_style(self):
        row = {"prompt": "cinematic lighting on a lighthouse",
               "streams": ["image-tag:watercolor:205:AllTime"]}
        gap_corpus.label_row(row)
        self.assertEqual(row["style"], "cinematic_dark")
        gap_corpus.label_row(row, prefer_image_tags=True)
        self.assertEqual(row["style"], "watercolor")
        row["streams"].append("image-tag:ink:1463:AllTime")
        gap_corpus.label_row(row, prefer_image_tags=True)
        self.assertEqual(row["style"], "cinematic_dark")

    def test_cap_allocation_fills_overlapping_caps(self):
        caps = {"style": 1, "family": 1, "subject": 2, "genre": 2}
        rows = [
            {"id": 1, "style": "ink", "family": "A", "weight": 120, "subject": "plant", "genre": "none"},
            {"id": 2, "style": "ink", "family": "B", "weight": 110, "subject": "plant", "genre": "none"},
            {"id": 3, "style": "photo", "family": "A", "weight": 105, "subject": "plant", "genre": "none"},
        ]
        result = gap_corpus._fill_caps(rows, {1: rows[0]}, {1}, caps, 2)
        self.assertEqual(set(result), {2, 3})

    def test_cap_allocation_works_after_another_solve_in_the_same_process(self):
        import numpy as np
        from scipy.optimize import linprog, milp
        self.assertTrue(milp(-np.ones(4), integrality=np.ones(4), bounds=(0, 3)).success)
        self.assertTrue(linprog(-np.ones(4), A_ub=np.eye(4), b_ub=np.ones(4), method="highs").success)
        self.test_cap_allocation_fills_overlapping_caps()

    def test_pool_resolves_the_setting_when_no_flag_is_given(self):
        for flag, setting, expected in (([], False, False), ([], True, True), (["--sfw"], False, True)):
            with self.subTest(flag=flag, setting=setting), \
                    mock.patch("civitai_cache.sfw_enabled", side_effect=lambda v: setting if v is None else v), \
                    mock.patch.object(gap_corpus, "cmd_pool") as pool, mock.patch.object(Path, "mkdir"):
                gap_corpus.main(["--root", "corpus", "pool", *flag])
                self.assertIs(pool.call_args.args[1].sfw, expected)


FAKE_KEY = "fake-key-0123456789abcdef"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class GapCorpusKeyAndAdultLaneTests(unittest.TestCase):
    def test_key_is_read_by_path_from_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "k"
            key_file.write_text("\n" + FAKE_KEY + "\n")
            with mock.patch.dict(os.environ, {"ARTPIPE_CIVITAI_KEY_FILE": str(key_file)}):
                self.assertEqual(gap_corpus.civitai_key(), FAKE_KEY)
            with mock.patch.dict(os.environ, {"ARTPIPE_CIVITAI_KEY_FILE": str(Path(tmp) / "missing")}):
                self.assertEqual(gap_corpus.civitai_key(), "")

    def test_key_is_read_by_path_from_the_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "k"
            key_file.write_text(FAKE_KEY)
            env = {k: v for k, v in os.environ.items() if k != "ARTPIPE_CIVITAI_KEY_FILE"}
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch("art_config.load", return_value={"civitai_key_file": str(key_file)}):
                self.assertEqual(gap_corpus.civitai_key(), FAKE_KEY)

    def test_key_goes_only_in_the_authorization_header(self):
        seen = []

        def fake_open(req, timeout=0):
            seen.append(req)
            return FakeResponse(json.dumps({"items": [], "metadata": {}}).encode())

        with tempfile.TemporaryDirectory() as tmp, mock.patch("urllib.request.urlopen", fake_open):
            api = gap_corpus.Api(Path(tmp), FAKE_KEY)
            api.get("/api/v1/images", {"limit": 5, "browsingLevel": 24})
            self.assertEqual(seen[0].get_header("Authorization"), "Bearer " + FAKE_KEY)
            self.assertNotIn(FAKE_KEY, seen[0].full_url)
            for path in Path(tmp).rglob("*"):
                self.assertNotIn(FAKE_KEY, path.name)
                if path.is_file():
                    self.assertNotIn(FAKE_KEY, path.read_text())
            self.assertNotIn(FAKE_KEY, repr(vars(api).get("dir")))
            keyless = gap_corpus.Api(Path(tmp) / "b")
            keyless.get("/api/v1/images", {"limit": 5})
            self.assertIsNone(seen[1].get_header("Authorization"))

    def test_errors_never_carry_the_key(self):
        def boom(req, timeout=0):
            raise urllib.error.HTTPError(req.full_url, 403, "no", {}, None)

        with tempfile.TemporaryDirectory() as tmp, mock.patch("urllib.request.urlopen", boom), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertIsNone(gap_corpus.Api(Path(tmp), FAKE_KEY).get("/api/v1/images", {"limit": 1}))
            self.assertNotIn(FAKE_KEY, err.getvalue())

    def test_key_is_not_copied_onto_a_redirect(self):
        seen = []

        def fake_open(req, timeout=0):
            seen.append(req)
            return FakeResponse(json.dumps({"items": []}).encode())

        with tempfile.TemporaryDirectory() as tmp, mock.patch("urllib.request.urlopen", fake_open):
            gap_corpus.Api(Path(tmp), FAKE_KEY).get("/api/v1/images", {"limit": 1})
        moved = urllib.request.HTTPRedirectHandler().redirect_request(seen[0], None, 302, "Found", {}, "https://elsewhere.example/x")
        self.assertIsNone(moved.get_header("Authorization"))


if __name__ == "__main__":
    unittest.main()
