"""Offline unit tests for the shared Civitai REST API cache (`tools/artpipe/civitai_cache.py`)."""

from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import civitai_cache


class CivitaiCacheTests(unittest.TestCase):
    def test_no_content_filter_by_default_and_filter_is_opt_in(self):
        mixed = {"items": [{"id": 1, "url": "u1", "nsfw": False, "nsfwLevel": 1, "browsingLevel": 1},
                           {"id": 2, "url": "u2", "nsfw": True, "nsfwLevel": 8, "browsingLevel": 8}]}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {}, clear=False) as env:
            env.pop("ARTPIPE_CIVITAI_SFW", None)
            with mock.patch("art_config.load", return_value=mock.Mock(get=lambda k, d=None: None)):
                self.assertFalse(civitai_cache.sfw_enabled())
                dest = civitai_cache.write_entry("/api/v1/images", {"nsfw": "X"}, mixed, cache_dir=tmp)
                self.assertEqual(len(json.loads(dest.read_text())["response"]["items"]), 2)
                dest = civitai_cache.write_entry("/api/v1/images", {"limit": 1}, mixed, cache_dir=tmp, sfw_only=True)
                self.assertEqual([i["id"] for i in json.loads(dest.read_text())["response"]["items"]], [1])
            with mock.patch("art_config.load", return_value=mock.Mock(get=lambda k, d=None: True if k == "civitai_sfw" else d)):
                self.assertTrue(civitai_cache.sfw_enabled())
                self.assertFalse(civitai_cache.sfw_enabled(False))

    def test_canonical_keys_ignore_order_and_strip_secrets(self):
        k1, ep1, pairs1, q1 = civitai_cache.make_key(
            "https://civitai.com/api/v1/images/?token=secret123&nsfw=None",
            {"sort": "Most Reactions", "limit": 100, "withMeta": True, "unused": None},
        )
        k2, ep2, pairs2, q2 = civitai_cache.make_key(
            "images",
            [("withMeta", "true"), ("limit", "100"), ("nsfw", "None"), ("sort", "Most Reactions"), ("api_key", "xyz")],
        )
        self.assertEqual(k1, k2)
        self.assertEqual(ep1, "/api/v1/images")
        self.assertEqual(ep1, ep2)
        self.assertEqual(pairs1, pairs2)
        self.assertEqual(q1, q2)
        self.assertNotIn("secret123", q1)
        self.assertNotIn("xyz", q2)
        self.assertNotIn("token", q1)

    def test_rejects_non_civitai_host_and_traversal(self):
        with self.assertRaises(ValueError):
            civitai_cache.make_key("https://example.com/api/v1/models")
        with self.assertRaises(ValueError):
            civitai_cache.make_key("/api/v1/../secrets")

    def test_write_read_ttl_and_iter(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "civitai"
            payload = {"items": [{"id": 101055, "name": "SD XL"}], "metadata": {"totalItems": 1}}
            dest = civitai_cache.write_entry(
                "/api/v1/models",
                {"query": "SDXL", "limit": 1, "token": "never-write-me"},
                payload,
                cache_dir=cdir,
                sfw_only=True,
            )
            self.assertTrue(dest.is_file())
            self.assertIn("/responses/models/", dest.as_posix())
            raw_text = dest.read_text(encoding="utf-8")
            self.assertNotIn("never-write-me", raw_text)

            hit = civitai_cache.read_entry("models", {"limit": 1, "query": "SDXL"}, cache_dir=cdir)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit["schema"], civitai_cache.SCHEMA)
            self.assertEqual(hit["endpoint"], "/api/v1/models")
            self.assertEqual(hit["status"], 200)
            self.assertEqual(hit["response"], payload)
            self.assertEqual(civitai_cache.get_cached("/api/v1/models?query=SDXL&limit=1", cache_dir=cdir), payload)

            # Expired TTL returns None
            civitai_cache.write_entry(
                "/api/v1/model-versions/2612554",
                None,
                {"id": 2612554},
                fetched_at="2020-01-01T00:00:00.000000Z",
                cache_dir=cdir,
                sfw_only=True,
            )
            self.assertIsNone(
                civitai_cache.read_entry("/api/v1/model-versions/2612554", max_age_s=60.0, cache_dir=cdir)
            )
            self.assertEqual(
                civitai_cache.get_cached("/api/v1/model-versions/2612554", max_age_s=None, cache_dir=cdir),
                {"id": 2612554},
            )

            all_entries = list(civitai_cache.iter_entries(cache_dir=cdir))
            self.assertEqual(len(all_entries), 2)
            mv_entries = list(civitai_cache.iter_entries(resource="model-versions", cache_dir=cdir))
            self.assertEqual(len(mv_entries), 1)
            self.assertEqual(mv_entries[0]["response"]["id"], 2612554)

    def test_fetch_entry_caches_and_retries_429(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "civitai"
            calls = []

            class FakeResp:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return json.dumps({"items": [{"id": 42}]}).encode("utf-8")

            def fake_urlopen(req, timeout=30.0):
                calls.append(req.full_url)
                if len(calls) == 1:
                    raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, io.BytesIO(b""))
                return FakeResp()

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                first = civitai_cache.fetch_entry(
                    "/api/v1/images",
                    {"limit": 1, "nsfw": "None"},
                    cache_dir=cdir,
                    min_interval_s=0,
                    sfw_only=True,
                )
                self.assertFalse(first["cached"])
                self.assertEqual(first["response"], {"items": [{"id": 42}]})
                self.assertEqual(len(calls), 2)

                # Second call is served purely from disk cache without urlopen
                second = civitai_cache.fetch_entry(
                    "images",
                    {"nsfw": "None", "limit": 1},
                    cache_dir=cdir,
                    min_interval_s=0,
                    sfw_only=True,
                )
                self.assertTrue(second["cached"])
                self.assertEqual(second["response"], {"items": [{"id": 42}]})
                self.assertEqual(len(calls), 2)


class CacheContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        config = mock.patch("art_config.load", return_value={})
        config.start()
        self.addCleanup(config.stop)

    def test_rating_forms_and_nested_scrubbing(self):
        for item, expected in (
            (None, False),
            ({"nsfw": " False "}, True),
            ({"nsfw": "Soft"}, False),
            ({"nsfwLevel": " PG "}, True),
            ({"nsfwLevel": "mature"}, False),
            ({"nsfwLevel": 2}, False),
            ({"nsfwLevel": True}, True),
            ({"browsingLevel": 2}, False),
            ({"browsingLevel": True}, True),
            ({"browsingLevel": 1}, True),
        ):
            with self.subTest(item=item):
                self.assertIs(civitai_cache.is_sfw_image(item), expected)
        self.assertEqual(civitai_cache.scrub_nsfw({"id": 8, "nsfw": True, "name": "hidden"}),
                         {"id": 8, "nsfw": True, "filtered_nsfw": True})
        unsafe_version = {"id": 9, "modelId": 8, "model": {"nsfw": True}, "name": "hidden"}
        safe_image = {"id": 1, "browsingLevel": 1}
        model = {"id": 3, "url": "example", "nsfw": "unknown", "modelVersions": []}
        source = {"items": [safe_image, "placeholder", {"id": 2, "nsfw": True},
                            {"id": 4, "url": "example", "nsfw": "mature"},
                            {"id": 5, "browsingLevel": 2}, model],
                  "images": [safe_image, {"nsfwLevel": 4}], "modelVersions": [unsafe_version, 0]}
        self.assertEqual(civitai_cache.scrub_nsfw(source), {
            "items": [safe_image, "placeholder", model],
            "images": [safe_image],
            "modelVersions": [{"id": 9, "modelId": 8, "nsfw": True, "filtered_nsfw": True}, 0],
        })
        self.assertEqual(len(source["items"]), 6)

    def test_query_defaults_and_rating_validation(self):
        pairs = [["limit", "15"], ["sort", "Newest"]]
        for endpoint, rating in (("models", "false"), ("images", "None")):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(civitai_cache._enforce_sfw_query(f"/api/v1/{endpoint}", pairs),
                                 [["limit", "15"], ["nsfw", rating], ["sort", "Newest"]])
        for pair in (["NSFW", " 1 "], ["nsfw", "XXX"], ["browsingLevel", "2"]):
            with self.subTest(pair=pair), self.assertRaisesRegex(ValueError, "SFW filter"):
                civitai_cache._enforce_sfw_query("/api/v1/images", [pair])
        self.assertEqual(civitai_cache._enforce_sfw_query("/api/v1/model-versions/8", pairs), pairs)

    def test_query_collections_and_secrets(self):
        _, endpoint, pairs, query = civitai_cache.make_key(
            " https://www.civitai.com//api/v1/models/?tag=&APIKEY=sample&ACCESS_TOKEN=sample ",
            [("Authorization", "sample"), ("tag", (True, None, False, "a b")), ("tag", "a+b")],
        )
        self.assertEqual(endpoint, "/api/v1/models")
        self.assertEqual(pairs, [["tag", ""], ["tag", "a b"], ["tag", "a+b"], ["tag", "false"], ["tag", "true"]])
        self.assertEqual(query, "tag=&tag=a+b&tag=a%2Bb&tag=false&tag=true")
        for endpoint in (None, "", "   "):
            with self.subTest(endpoint=endpoint), self.assertRaisesRegex(ValueError, "non-empty string"):
                civitai_cache.make_key(endpoint)

    def test_cache_directory_precedence(self):
        explicit = self.cache / "explicit"
        canonical = self.cache / "canonical"
        override = self.cache / "override"
        runtime = self.cache / "runtime"
        canonical.mkdir()
        env = {"ARTPIPE_CIVITAI_CACHE": str(override), "ARTPIPE_CANONICAL": str(canonical),
               "ARTPIPE_HOME": str(runtime)}
        with mock.patch.dict("os.environ", env, clear=True):
            self.assertEqual(civitai_cache.default_cache_dir(explicit), explicit / "data/artpipe/civitai")
            self.assertEqual(civitai_cache.default_cache_dir(), override)
        env.pop("ARTPIPE_CIVITAI_CACHE")
        with mock.patch.dict("os.environ", env, clear=True):
            self.assertEqual(civitai_cache.default_cache_dir(), runtime / "data/artpipe/civitai")
            (canonical / "art.py").touch()
            self.assertEqual(civitai_cache.default_cache_dir(), canonical / "data/artpipe/civitai")
        with mock.patch.dict("os.environ", {}, clear=True), mock.patch.object(civitai_cache.paths, "runtime_home", runtime):
            self.assertEqual(civitai_cache.default_cache_dir(), runtime / "data/artpipe/civitai")

    def test_envelope_validation_ttl_and_interrupted_write_cleanup(self):
        stamp = "2000-01-01T00:00:00Z"
        path = civitai_cache.write_entry("Models", {"q": "café"}, {"name": "café"},
                                         fetched_at=stamp, status=201, cache_dir=self.cache)
        key, endpoint, pairs, query = civitai_cache.make_key("Models", {"q": "café"})
        self.assertEqual(path.relative_to(self.cache).parts, ("responses", "models", key[:2], f"{key}.json"))
        envelope = {"schema": civitai_cache.SCHEMA, "key": key, "endpoint": endpoint, "params": pairs,
                    "query": query, "url": "https://civitai.com/api/v1/Models?q=caf%C3%A9",
                    "status": 201, "response": {"name": "café"}, "fetched_at": stamp,
                    "fetched_epoch": 946684800.0}
        self.assertEqual(json.loads(path.read_text()), envelope)
        self.assertTrue(path.read_bytes().endswith(b"\n"))
        with mock.patch.object(civitai_cache.time, "time", return_value=946684810):
            get = lambda: civitai_cache.read_entry("Models", {"q": "café"}, cache_dir=self.cache, max_age_s=10)
            self.assertEqual(get(), envelope)
            for field, value in (("schema", "invalid"), ("key", "invalid"), ("endpoint", "/elsewhere"),
                                 ("query", ""), ("fetched_epoch", 946684799),
                                 ("fetched_at", "invalid")):
                invalid = {**envelope, field: value}
                if field == "fetched_at":
                    invalid.pop("fetched_epoch")
                path.write_text(json.dumps(invalid))
                with self.subTest(field=field):
                    self.assertIsNone(get())
            legacy = dict(envelope)
            legacy.pop("fetched_epoch")
            path.write_text(json.dumps(legacy))
            self.assertEqual(get(), legacy)
        aware = "2000-01-01T01:00:00+01:00"
        self.assertEqual(civitai_cache._parse_iso_epoch(aware), 946684800.0)
        self.assertEqual(civitai_cache._parse_iso_epoch(" 2000-01-01T00:00:00.125Z "), 946684800.125)
        with mock.patch.object(civitai_cache.os, "replace", side_effect=OSError("write interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                civitai_cache.write_entry("Models", {"q": "café"}, 4, cache_dir=self.cache)
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(json.loads(path.read_text()), legacy)

    def test_iter_skips_invalid_entries_and_non_bucket_paths(self):
        path = civitai_cache.write_entry("models", {}, {"name": "sample"}, cache_dir=self.cache)
        self.assertEqual(civitai_cache.entry_path("/api/v1/Invalid.Name", cache_dir=self.cache).parts[-3], "other")
        self.assertEqual(civitai_cache.entry_path("/api/current/models", cache_dir=self.cache).parts[-3], "other")
        (path.parent / ".partial.json").write_text(path.read_text())
        (path.parent / "corrupt.json").write_text("{")
        (path.parent / "version.json").write_text('{"schema":"unexpected"}')
        (path.parent / "array.json").write_text("[]")
        (self.cache / "responses" / "leaf").write_text("example")
        expected = [json.loads(path.read_text())]
        self.assertEqual(list(civitai_cache.iter_entries(cache_dir=self.cache)), expected)
        self.assertEqual(list(civitai_cache.iter_entries(cache_dir=self.cache, resource="absent")), [])
        with self.assertRaises(ValueError):
            list(civitai_cache.iter_entries(cache_dir=self.cache, resource="bad.name"))

    @staticmethod
    def _response(text=b'{"name":"sample"}', status=206):
        response = mock.MagicMock(status=status)
        response.__enter__.return_value = response
        response.read.return_value = text
        return response

    @staticmethod
    def _http_error(code, headers=None):
        return urllib.error.HTTPError("https://civitai.com", code, "server", headers, None)

    def test_fetch_refresh_headers_rate_limit_and_http_retries(self):
        civitai_cache.write_entry("models", {}, {"stale": True}, cache_dir=self.cache)
        responses = [self._http_error(503, {"Retry-After": "40"}), self._http_error(500), self._response()]
        with (mock.patch.object(civitai_cache, "_LAST_FETCH_MONO", 9.75),
              mock.patch.object(civitai_cache.time, "monotonic",
                                side_effect=(10, 10.25, 41, 41.25, 44.5, 44.5)),
              mock.patch.object(civitai_cache.time, "sleep") as sleep,
              mock.patch.object(civitai_cache.urllib.request, "urlopen", side_effect=responses) as urlopen):
            result = civitai_cache.fetch_entry("models", cache_dir=self.cache, token=" sample ",
                                               refresh=True, timeout=7, min_interval_s=0.5)
        self.assertEqual((result["response"], result["status"], result["cached"]), ({"name": "sample"}, 206, False))
        self.assertEqual(sleep.call_args_list, [mock.call(0.25), mock.call(30), mock.call(3)])
        self.assertEqual(len(urlopen.call_args_list), 3)
        for call in urlopen.call_args_list:
            request, = call.args
            self.assertEqual(call.kwargs, {"timeout": 7})
            self.assertEqual(request.full_url, "https://civitai.com/api/v1/models")
            self.assertEqual(request.get_method(), "GET")
            self.assertEqual(dict(request.header_items()),
                             {"User-agent": "artpipe-civitai-cache/1.0", "Accept": "application/json",
                              "Authorization": "Bearer sample"})

    def test_fetch_retry_bounds_for_transport_and_invalid_json(self):
        failures = [TimeoutError("slow"), self._response(b"{"), urllib.error.URLError("unavailable")]
        with (mock.patch.object(civitai_cache.urllib.request, "urlopen", side_effect=failures) as urlopen,
              mock.patch.object(civitai_cache.time, "sleep") as sleep):
            with self.assertRaisesRegex(urllib.error.URLError, "unavailable"):
                civitai_cache.fetch_entry("models", cache_dir=self.cache, retries=3, min_interval_s=0)
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(sleep.call_args_list, [mock.call(1), mock.call(2)])
        for retries, expected in ((0, 1), (1, 1), (4, 4), (None, 4)):
            options = {} if retries is None else {"retries": retries}
            with (self.subTest(retries=retries),
                mock.patch.object(civitai_cache.urllib.request, "urlopen", side_effect=self._http_error(503)) as urlopen,
                mock.patch.object(civitai_cache.time, "sleep")):
                with self.assertRaises(urllib.error.HTTPError):
                    civitai_cache.fetch_entry("models", cache_dir=self.cache, min_interval_s=0, **options)
                self.assertEqual(urlopen.call_count, expected)

    def test_fetch_starts_without_a_phantom_wait_and_retries_only_within_budget(self):
        spec = importlib.util.spec_from_file_location("fresh_cache_fixture", civitai_cache.__file__)
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        errors = [self._http_error(503), self._http_error(503)]
        with (mock.patch.object(fresh.time, "monotonic", side_effect=(0.5, 0.5, 2, 2)),
              mock.patch.object(fresh.time, "sleep") as sleep,
              mock.patch.object(fresh.urllib.request, "urlopen", side_effect=errors) as urlopen):
            with self.assertRaises(urllib.error.HTTPError) as caught:
                fresh.fetch_entry("models", cache_dir=self.cache, min_interval_s=0.5, retries=2)
        self.assertIs(caught.exception, errors[1])
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sleep.call_args_list, [mock.call(1.5)])

    def test_cli_results_and_help(self):
        def run(*args):
            dest = io.StringIO()
            with redirect_stdout(dest):
                status = civitai_cache._cli([*args, "--cache-dir", str(self.cache)])
            return status, dest.getvalue()

        self.assertEqual(run("dir"), (0, f"{self.cache}\n"))
        civitai_cache.write_entry("models", {"q": "a=b"}, {"name": "café"}, cache_dir=self.cache)
        status, result = run("stats")
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(result), {"ok": True, "cache_dir": str(self.cache), "total": 1, "by_resource": {"models": 1}})
        status, result = run("get", "models", "--param", "q=a=b", "--cache-only", "--max-age", "60")
        self.assertEqual((status, json.loads(result)), (0, {"name": "café"}))
        self.assertIn("café", result)
        status, result = run("get", "models", "-p", "q=a=b", "--cache-only", "--envelope")
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(result), {**civitai_cache.read_entry("models", {"q": "a=b"}, cache_dir=self.cache),
                                             "cached": True})
        status, result = run("get", "models", "--cache-only")
        self.assertEqual((status, json.loads(result)), (1, {"ok": False, "cached": False, "error": "cache_miss"}))
        with self.assertRaisesRegex(SystemExit, "requires KEY=VALUE"):
            run("get", "models", "-p", "bad")
        expected_help = {
            "dir": ["Override cache directory"],
            "get": ["Endpoint path or full", "Query parameter KEY=VALUE", "Bypass cache and",
                    "Maximum cache age", "Print the full cache envelope", "Override cache directory"],
            "stats": ["Override cache directory"],
        }
        for command, help_lines in expected_help.items():
            dest = io.StringIO()
            with redirect_stdout(dest), self.assertRaises(SystemExit) as exit_context:
                civitai_cache._cli([command, "--help"])
            self.assertEqual(exit_context.exception.code, 0)
            for line in help_lines:
                self.assertIn(line, dest.getvalue())
        dest = io.StringIO()
        with redirect_stdout(dest), self.assertRaises(SystemExit):
            civitai_cache._cli(["--help"])
        self.assertIn("Print the resolved shared cache directory", dest.getvalue())


if __name__ == "__main__":
    unittest.main()
