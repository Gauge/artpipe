"""Layered settings, roles, endpoints, key references, terms and schema (`./art config`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools/artpipe", ROOT / "eval/artpipe"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import art_config as C  # noqa: E402
from config_fakes import FakeComfy, FakeOpenAI  # noqa: E402

CLEAN = {k: v for k, v in os.environ.items() if not k.startswith("ARTPIPE_") and k != "COMFY_PORT"}


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        env = dict(CLEAN, ARTPIPE_HOME=str(self.home))
        self._env = mock.patch.dict(os.environ, env, clear=True)
        self._env.start()
        self.addCleanup(self._env.stop)
        self.addCleanup(self._tmp.cleanup)

    def write(self, rel, doc):
        p = self.home / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc))
        return p

    def load(self, **kw):
        return C.load(self.home, **kw)

    def endpoint(self, name, url, model="test-model", *, location="self-hosted", accept=True, role="vision"):
        """Declare an endpoint in the install file and record the user's acceptance, as a caller would."""
        C.store([f"endpoints.{name}.type=openai", f"endpoints.{name}.url={url}", f"endpoints.{name}.model={model}",
                 *([f"endpoints.{name}.location={location}"] if location else []),
                 *([f"roles.{role}={name}"] if role else [])], home=self.home)
        if accept:
            C.store([f"endpoints.{name}.terms.accepted_by=user"], home=self.home, by="user")


class PrecedenceTests(Base):
    def test_each_layer_overrides_the_one_below_and_reports_its_origin(self):
        self.write("data/artpipe/setup.json", {"schema": "artpipe.setup/1", "answers": {
            "gpu_device": {"value": "cuda:0", "by": "caller"}, "vlm_max_slots": {"value": 2, "by": "caller"}}})
        self.write("data/artpipe/extensions/projects/game/config.json",
                   {"answers": {"vlm_max_slots": {"value": 3}}, "settings": {"threads": 6}})
        cfg = self.load()
        self.assertEqual((cfg.get("vlm_max_slots"), cfg.origin["vlm_max_slots"]), (2, "install"))
        cfg = self.load(project="game")
        self.assertEqual((cfg.get("vlm_max_slots"), cfg.origin["vlm_max_slots"]), (3, "project:game"))
        self.assertEqual(cfg.get("threads"), 6)
        os.environ.update(ARTPIPE_VLM_MAX_SLOTS="4")
        cfg = self.load(project="game")
        self.assertEqual((cfg.get("vlm_max_slots"), cfg.origin["vlm_max_slots"]), (4, "env:ARTPIPE_VLM_MAX_SLOTS"))
        cfg = self.load(project="game", job={"vlm_max_slots": 5})
        self.assertEqual((cfg.get("vlm_max_slots"), cfg.origin["vlm_max_slots"]), (5, "job"))
        os.environ.update(ARTPIPE_GPU_DEVICE="none")
        self.assertIsNone(self.load().get("gpu_device"))   # env clears a file value
        self.assertEqual(self.load().get("vlm_max_slots"), 4)

    def test_project_selected_by_env_and_install_only_answers_refused(self):
        self.write("data/artpipe/extensions/projects/p1/config.json",
                   {"answers": {"downloads": {"value": "yes"}}, "settings": {"threads": 2}})
        os.environ.update(ARTPIPE_PROJECT="p1")
        cfg = self.load()
        self.assertEqual(cfg.get("threads"), 2)
        self.assertIsNone(cfg.get("downloads"))
        self.assertIn("downloads", [p["key"] for p in C.problems(cfg, network=False)])
        with self.assertRaises(ValueError):
            C.store(["downloads=yes"], project="p1", home=self.home)

    def test_config_edit_uses_the_same_project_as_config_read(self):
        import argparse

        C.store(["threads=7"], home=self.home)
        C.store(["threads=3"], project="p1", home=self.home)
        os.environ["ARTPIPE_PROJECT"] = "p1"
        parser = argparse.ArgumentParser()
        C.add_parser(parser.add_subparsers())
        written = C.command(parser.parse_args(["config", "--set", "threads=2", "--offline"]))
        self.assertTrue(written["file"].endswith("projects/p1/config.json"))
        self.assertEqual(self.load().get("threads"), 2)
        self.assertEqual(self.load(project="").get("threads"), 7)
        C.command(parser.parse_args(["config", "--unset", "threads", "--offline"]))
        self.assertEqual(self.load().get("threads"), 7)

    def test_extensions_folder_can_live_elsewhere(self):
        with tempfile.TemporaryDirectory() as ext:
            Path(ext, "projects/g").mkdir(parents=True)
            Path(ext, "projects/g/config.json").write_text(json.dumps({"settings": {"threads": 9}}))
            os.environ.update(ARTPIPE_EXTENSIONS=ext)
            self.assertEqual(self.load(project="g").get("threads"), 9)
            self.assertEqual(C.extensions_dir(self.home), Path(ext).resolve())

    def test_comfy_address_aliases_and_one_address(self):
        self.assertEqual(C.comfy(self.load())["url"], "http://127.0.0.1:8188")
        os.environ.update(COMFY_PORT="8190")
        self.assertEqual(C.comfy(self.load())["port"], 8190)
        os.environ.update(ARTPIPE_COMFY_URL="https://gpu.example.com/comfy")
        info = C.comfy(self.load())
        self.assertEqual((info["scheme"], info["host"], info["port"], info["prefix"]),
                         ("https", "gpu.example.com", 443, "/comfy"))
        self.assertFalse(info["local"] or info["shared_files"])
        self.assertTrue(C.comfy(self.load(job={"endpoints.comfy.shared_files": True}))["shared_files"])
        os.environ.update(ARTPIPE_COMFY_URL="http://localhost:8211")
        self.assertTrue(C.comfy(self.load())["local"])
        os.environ.update(ARTPIPE_COMFY_URL="http://[::1]:8211")
        self.assertFalse(C.comfy(self.load())["local"])   # managed servers listen on IPv4 loopback

    def test_unknown_role_endpoint_is_reported_not_replaced(self):
        cfg = self.load(job={"roles.generate": "nowhere"})
        info = C.comfy(cfg)
        self.assertEqual(info["problem"].code, "endpoint_unknown")
        self.assertIn("endpoint_unknown", [p["code"] for p in C.problems(cfg, network=False)])


class EndpointTests(Base):
    def test_vlm_env_defines_endpoint_env_for_vision_and_judge(self):
        os.environ.update(ARTPIPE_VLM_URL="http://127.0.0.1:9/v1", ARTPIPE_VLM_MODEL="m")
        cfg = self.load()
        self.assertEqual(cfg.role("judge"), ("env", "env:ARTPIPE_VLM_URL"))
        self.assertEqual(cfg.role("describe")[0], "env")
        self.assertEqual(C.resolve("vision", cfg)["model"], "m")

    def test_role_resolution_errors(self):
        cases = [({}, "describe", "role_unset"),
                 ({"roles.vision": "ghost"}, "vision", "endpoint_unknown"),
                 ({"roles.vision": "comfy"}, "vision", "provider_unsupported"),
                 ({"roles.vision": "a", "endpoints.a.type": "openai"}, "vision", "endpoint_incomplete")]
        for job, role, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(C.ConfigProblem) as cm:
                    C.resolve(role, self.load(job=job))
                self.assertEqual(cm.exception.code, code)
                self.assertTrue(cm.exception.fix)

    def test_keys_are_read_by_reference_and_never_shown(self):
        secret = "sk-test-0123456789abcdef"
        kf = self.home / "keys.json"
        kf.write_text(json.dumps({"auth": {"key": secret}}))
        base = {"roles.vision": "a", "endpoints.a.type": "openai", "endpoints.a.url": "http://127.0.0.1:9/v1",
                "endpoints.a.model": "m"}
        cases = [({"endpoints.a.key.file": str(kf), "endpoints.a.key.path": "auth.key"}, secret, None),
                 ({"endpoints.a.key.file": str(kf), "endpoints.a.key.path": "auth.nope"}, None, "key_unreadable"),
                 ({"endpoints.a.key.file": str(self.home / "missing.json")}, None, "key_missing"),
                 ({"endpoints.a.key.env": "A_KEY"}, None, "key_missing")]
        for extra, want, code in cases:
            with self.subTest(extra=sorted(extra)):
                cfg = self.load(job={**base, **extra})
                ep = C.resolve("vision", cfg)
                if code:
                    with self.assertRaises(C.ConfigProblem) as cm:
                        C.read_key(ep)
                    self.assertEqual(cm.exception.code, code)
                else:
                    self.assertEqual(C.read_key(ep), want)
                shown = json.dumps([C.summary(cfg, full=True), C.problems(cfg, network=False), C.record(cfg)])
                self.assertNotIn(secret, shown)
        os.environ["A_KEY"] = secret
        cfg = self.load(job={**base, "endpoints.a.key.env": "A_KEY"})
        self.assertEqual(C.read_key(C.resolve("vision", cfg)), secret)
        self.assertNotIn("A_KEY", C.scrub_env(dict(os.environ), cfg))

    def test_terms_gate_once_per_endpoint_and_host(self):
        self.endpoint("s", "https://a.example/v1", location="third-party", accept=False)
        with self.assertRaises(C.ConfigProblem) as cm:
            C.require_terms(C.resolve("vision", self.load()))
        self.assertEqual(cm.exception.code, "terms_unrecorded")
        with self.assertRaises(ValueError):   # only the user can accept
            C.store(["endpoints.s.terms.accepted_by=user"], home=self.home)
        C.store(["endpoints.s.terms.accepted_by=user"], home=self.home, by="user")
        C.require_terms(C.resolve("vision", self.load()))
        C.store(["endpoints.s.url=https://b.example/v1"], home=self.home)
        with self.assertRaises(C.ConfigProblem):   # a new host needs a new acceptance
            C.require_terms(C.resolve("vision", self.load()))
        cfg = self.load(job={"endpoints.s.terms.accepted_by": "user", "endpoints.s.terms.host": "b.example"})
        self.assertFalse(C.terms_ok(C.resolve("vision", cfg)))   # a job field cannot claim acceptance
        self.assertIn("setting_invalid", {p["code"] for p in C.problems(cfg, network=False)})

    def test_operator_decides_whether_terms_are_needed(self):
        def gate():
            return C.resolve("vision", self.load())
        # built-in local and the default ComfyUI on this host are self without a record
        self.assertEqual((C.operator(C.comfy(self.load())["endpoint"]), C.comfy(self.load())["terms_needed"]), ("self", False))
        # unknown operator on a non-loopback address: refused, and the message says what to set and why
        self.endpoint("s", "http://192.168.1.20:8000/v1", location=None, accept=False)
        info = C.summary(self.load())["endpoints"]["s"]
        self.assertEqual((info["operator"], info["terms_needed"], info["terms"]), (None, True, "unrecorded"))
        with self.assertRaises(C.ConfigProblem) as cm:
            C.require_terms(gate())
        self.assertEqual(cm.exception.code, "terms_unrecorded")
        fix = cm.exception.fix
        self.assertTrue(fix.startswith("ask your user"), fix)  # the user decides; the caller never sets it
        self.assertIn("operator=self --by user for their own server", fix)
        self.assertIn("terms.accepted_by=user --by user for a third party", fix)
        self.assertEqual(fix.count(". "), 0, fix)  # one sentence
        # a caller cannot declare it, and neither can a job field
        with self.assertRaises(ValueError):
            C.store(["endpoints.s.operator=self"], home=self.home)
        cfg = self.load(job={"endpoints.s.operator": "self", "endpoints.s.operator_host": "192.168.1.20"})
        self.assertFalse(C.terms_ok(C.resolve("vision", cfg)))
        self.assertIn("setting_invalid", {p["code"] for p in C.problems(cfg, network=False)})
        # self needs no terms and records no acceptance
        C.store(["endpoints.s.operator=self"], home=self.home, by="user")
        C.require_terms(gate())
        info = C.summary(self.load())["endpoints"]["s"]
        self.assertEqual((info["operator"], info["terms_needed"], info["terms"]), ("self", False, "not needed (operator self)"))
        self.assertNotIn("terms_unrecorded", {p["code"] for p in C.problems(self.load(), network=False)})
        # the declaration is bound to the host it was made for
        C.store(["endpoints.s.url=https://hosted.example/v1"], home=self.home)
        self.assertIsNone(C.operator(gate()))
        with self.assertRaises(C.ConfigProblem):
            C.require_terms(gate())
        # third_party needs the user's acceptance of its terms
        C.store(["endpoints.s.operator=third_party"], home=self.home, by="user")
        self.assertEqual(C.operator(gate()), "third_party")
        with self.assertRaises(C.ConfigProblem) as cm:
            C.require_terms(gate())
        self.assertEqual(cm.exception.code, "terms_unrecorded")
        self.assertIn("terms.accepted_by=user", cm.exception.fix)
        C.store(["endpoints.s.terms.accepted_by=user"], home=self.home, by="user")
        C.require_terms(gate())
        self.assertEqual(C.summary(self.load())["endpoints"]["s"]["terms"], "accepted")

    def test_tunnelled_loopback_endpoint_is_not_treated_as_local(self):
        # An SSH tunnel or port-forward makes a remote service answer on 127.0.0.1.
        self.endpoint("tun", "http://127.0.0.1:18080/v1", location=None, accept=False)
        cfg = self.load()
        codes = {p["code"] for p in C.problems(cfg, network=False)}
        self.assertEqual(codes, {"location_undeclared", "terms_unrecorded"})
        import vlm_client
        with mock.patch.object(vlm_client, "_request", side_effect=AssertionError("must not send")):
            with self.assertRaises(C.ConfigProblem):
                vlm_client.ask("q", [], cache=False)
        C.store(["endpoints.tun.location=self-hosted"], home=self.home)
        C.store(["endpoints.tun.terms.accepted_by=user"], home=self.home, by="user")
        self.assertEqual(C.problems(self.load(), network=False), [])
        # A stored non-default loopback URL without location (e.g. tunnel) is gated until declared.
        C.store(["endpoints.comfy.url=http://127.0.0.1:18188"], home=self.home)
        info = C.comfy(self.load())
        self.assertFalse(info["on_host"] or info["terms_ok"])
        self.assertIn("location_undeclared", {p["code"] for p in C.problems(self.load(), network=False)})
        C.store(["endpoints.comfy.location=self-hosted"], home=self.home)
        info = C.comfy(self.load())
        self.assertFalse(info["local"] or info["shared_files"])   # not managed, files copied back
        C.store(["endpoints.comfy.location=local"], home=self.home)
        self.assertTrue(C.comfy(self.load())["on_host"])

    def test_default_and_port_comfy_run_on_this_host(self):
        self.assertTrue(C.comfy(self.load())["terms_ok"])
        os.environ.update(COMFY_PORT="8190")
        info = C.comfy(self.load())
        self.assertTrue(info["on_host"] and info["local"] and info["shared_files"])

    def test_loopback_artpipe_comfy_url_matches_comfy_port_for_terms_and_local(self):
        os.environ.update(ARTPIPE_COMFY_URL="http://127.0.0.1:8299")
        info = C.comfy(self.load())
        self.assertTrue(info["on_host"] and info["local"] and info["terms_ok"])
        self.assertEqual(C.problems(self.load(), network=False), [])
        C.store(["endpoints.comfy.url=http://127.0.0.1:8299", "endpoints.comfy.location=self-hosted"], home=self.home)
        tunnel = C.comfy(self.load())
        self.assertFalse(tunnel["on_host"] or tunnel["local"] or tunnel["terms_ok"])

    def test_stored_comfy_location_holds_only_for_the_stored_address(self):
        near, far = "http://127.0.0.1:8299", "https://far.example:8188"
        for stored, word, given, local in (
                ("http://127.0.0.1:8188", "local", far, False), ("http://127.0.0.1:8188", "local", near, True),
                (far, "self-hosted", near, True), (far, "self-hosted", "https://other.example", False)):
            with self.subTest(stored=stored, given=given):
                C.store([f"endpoints.comfy.url={stored}", f"endpoints.comfy.location={word}"], home=self.home)
                os.environ.update(ARTPIPE_COMFY_URL=given)
                info = C.comfy(self.load())
                self.assertEqual((info["on_host"], info["local"], info["terms_ok"]), (local,) * 3)
        os.environ.update(ARTPIPE_COMFY_URL=far + "/")
        self.assertEqual(self.load().values["endpoints.comfy.location"], "self-hosted")

    def test_config_advises_setup_not_comfy_start_when_comfyui_missing(self):
        cfg = self.load()
        with mock.patch.object(C, "probe", return_value={"reachable": False, "error": "refused"}):
            report = C.problems(cfg, home=self.home)
        err = next(row for row in report if row["code"] == "endpoint_unreachable")
        self.assertIn("./art setup --tools --stage comfy", err["fix"])
        self.assertNotIn("./art comfy start", err["fix"])


    def test_metering_gate_and_provenance_follow_the_host(self):
        self.endpoint("s", "https://a.example/v1", location="third-party", accept=False)
        for value, effective, approved in (("unknown", "unknown", False), ("true", True, False), ("false", False, True)):
            with self.subTest(value=value):
                C.store([f"endpoints.s.metered={value}"], home=self.home, by="caller")
                cfg = self.load()
                info = C.summary(cfg)["endpoints"]["s"]
                self.assertIs(info["terms_needed"], not approved)
                self.assertEqual(info["metered"], effective)
                self.assertEqual(info["metered_by"], "caller")
                self.assertEqual(info["metered_host"], "a.example")
                self.assertTrue(info["metered_at"])
                self.assertEqual(C.terms_ok(C.resolve("vision", cfg)), approved)
                codes = {p["code"] for p in C.problems(cfg, network=False)}
                self.assertEqual("terms_unrecorded" not in codes, approved)
        C.store(["endpoints.s.url=https://a.example:8443/other"], home=self.home)
        C.require_terms(C.resolve("vision", self.load()))
        C.store(["endpoints.s.url=https://b.example/v1"], home=self.home)
        cfg = self.load(job={"endpoints.s.metered": False, "endpoints.s.metered_host": "b.example"})
        with self.assertRaises(C.ConfigProblem) as cm:
            C.require_terms(C.resolve("vision", cfg))
        self.assertEqual(cm.exception.code, "terms_unrecorded")
        self.assertIn("setting_invalid", {p["code"] for p in C.problems(cfg, network=False)})
        self.assertEqual(C.metering(cfg.endpoint("s")), {"metered": "unknown"})
        with self.assertRaisesRegex(ValueError, "set automatically"):
            C.store(["endpoints.s.metered_host=b.example"], home=self.home)
        C.store(unset=["endpoints.s.metered"], home=self.home)
        self.assertNotIn("metered_host", self.load().endpoint("s"))

    def test_env_records_name_the_variables_needed_and_bind_to_the_env_host(self):
        for record, by in (("operator=self", "user"), ("metered=false", "caller")):
            with self.subTest(record=record):
                pairs = [f"endpoints.env.{record}"]
                with self.assertRaisesRegex(ValueError, "ARTPIPE_VLM_URL.*ARTPIPE_VLM_MODEL"):
                    C.store(pairs, home=self.home, by=by, env={})
                env = {"ARTPIPE_VLM_URL": "https://a.example/v1", "ARTPIPE_VLM_MODEL": "test-model"}
                C.store(pairs, home=self.home, by=by, env=env)
                C.require_terms(C.resolve("vision", self.load(env=env)))
                env["ARTPIPE_VLM_URL"] = "https://b.example/v1"
                self.assertFalse(C.terms_ok(C.resolve("vision", self.load(env=env))))
                C.store(unset=[pairs[0].partition("=")[0]], home=self.home)


class FileTests(Base):
    def test_v1_file_migrates_in_place_and_old_readers_still_work(self):
        p = self.write("data/artpipe/setup.json", {"schema": "artpipe.setup/1", "answers": {
            "downloads": {"value": "yes", "by": "user", "at": "t"}}})
        C.store(["roles.vision=off", "threads=4"], home=self.home)
        doc = json.loads(p.read_text())
        self.assertEqual(doc["schema"], C.SCHEMA)
        self.assertEqual(doc["answers"]["downloads"], {"value": "yes", "by": "user", "at": "t"})
        self.assertEqual(C.validate(doc), [])
        import setup_settings
        self.assertEqual(setup_settings.load(self.home)["downloads"], "yes")
        setup_settings.store(["model_storage_gb=50"], home=self.home)   # the setup writer keeps settings
        doc = json.loads(p.read_text())
        self.assertEqual(doc["settings"]["threads"], 4)
        self.assertEqual(self.load().get("model_storage_gb"), 50)
        C.store(unset=["threads"], home=self.home)
        self.assertNotIn("threads", json.loads(p.read_text())["settings"])

    def test_schema_rejects_bad_edits(self):
        good = {"schema": C.SCHEMA, "answers": {"downloads": "no"},
                "settings": {"roles": {"vision": "s"}, "endpoints": {"s": {"type": "openai", "url": "https://x/v1",
                             "key": {"env": "K"}, "terms": {"accepted_by": "user"}}}}}
        self.assertEqual(C.validate(good), [])
        bad = [{"settings": {"threads": 0}}, {"settings": {"roles": {"painter": "s"}}},
               {"settings": {"endpoints": {"local": {"type": "openai"}}}},
               {"settings": {"endpoints": {"s": {"type": "ftp"}}}},
               {"settings": {"endpoints": {"s": {"key": "sk-raw"}}}},
               {"answers": {"downloads": "maybe"}}, {"colour": 1}]
        for doc in bad:
            with self.subTest(doc=doc):
                self.assertTrue(C.validate(doc))
        self.assertTrue(json.dumps(C.json_schema()))

    def test_repeated_set_and_unset_options_accumulate(self):
        import argparse
        sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
        C.add_parser(sub)
        args = sub.choices["config"].parse_args(["--set", "a=1", "--set", "b=2", "c=3", "--unset", "x", "--unset", "y"])
        self.assertEqual((args.set, args.unset), (["a=1", "b=2", "c=3"], ["x", "y"]))

    def test_invalid_values_in_files_are_reported(self):
        self.write("data/artpipe/setup.json", {"settings": {"threads": -2, "colour": "red"}})
        codes = {p["code"] for p in C.problems(self.load(), network=False)}
        self.assertEqual(codes, {"setting_invalid", "setting_unknown"})


class ProbeTests(Base):
    def _cfg(self, srv, model="test-model"):
        self.endpoint("f", srv.url, model)
        return self.load()

    def test_probe_outcomes(self):
        cases = [("ok", "test-model", set()), ("wrong_model", "test-model", {"model_not_served"}),
                 ("auth", "test-model", {"key_rejected"}), ("bad_json", "test-model", {"endpoint_unreachable"}),
                 ("error", "test-model", {"endpoint_error"})]
        for mode, model, want in cases:
            with self.subTest(mode=mode), FakeOpenAI(mode) as srv:
                codes = {p["code"] for p in C.problems(self._cfg(srv, model), fresh=True, probe_comfy=False)}
                self.assertEqual(codes, want)
        self.endpoint("d", "http://127.0.0.1:9/v1", "m")
        cfg = self.load()
        self.assertIn("endpoint_unreachable", {p["code"] for p in C.problems(cfg, fresh=True, probe_comfy=False)})

    def test_vlm_client_uses_the_role_and_sends_the_key(self):
        import vlm_client
        os.environ.update(K1="secret-k1")
        with FakeOpenAI(reply="judged", key="secret-k1") as srv:
            os.environ.update(ARTPIPE_SETUP_FILE=str(self.home / "data/artpipe/setup.json"))
            with mock.patch("paths.resolve_runtime_home", return_value=self.home), \
                    mock.patch("paths.code_root", self.home):
                C.store([f"endpoints.j.type=openai", f"endpoints.j.url={srv.url}", "endpoints.j.model=test-model",
                         "endpoints.j.key.env=K1", "endpoints.j.location=self-hosted", "roles.judge=j"])
                C.store(["endpoints.j.terms.accepted_by=user"], by="user")
                self.assertFalse(vlm_client.configured())
                with vlm_client.use_role("judge"):
                    self.assertEqual(vlm_client.ask("q", [], cache=False), "judged")
        self.assertEqual(srv.requests[-1]["auth"], "Bearer secret-k1")

    def test_vlm_client_sends_inputs_to_a_caller_declared_unmetered_endpoint(self):
        import vlm_client
        with FakeOpenAI(reply="described") as srv:
            self.endpoint("s", srv.url, accept=False)
            with self.assertRaises(C.ConfigProblem):
                vlm_client.ask("q", [], cache=False)
            self.assertEqual(srv.requests, [])
            C.store(["endpoints.s.metered=false"], home=self.home, by="caller")
            self.assertEqual(vlm_client.ask("q", [], cache=False), "described")
            self.assertEqual(len(srv.requests), 1)


class ComfyServerTests(Base):
    def test_remote_outputs_are_mirrored_into_the_local_output_folder(self):
        import comfy_server as S
        outputs = {"p1": {"artpipe/run/step": {"pass-01_00001_.png": b"PNG1"}, "other": {"x.png": b"no"}}}
        with FakeComfy(outputs=outputs, prefix="/c") as srv:
            cfg = self.load(job={"endpoints.comfy.url": srv.url})
            info = C.comfy(cfg)
            with mock.patch.multiple(S, COMFY=info, PORT=info["port"], SHARED_FILES=False, ROOT=self.home):
                self.assertEqual(S.mirror_outputs("p1", "artpipe/run/step"), 1)
                self.assertEqual(S.api("/system_stats")["system"]["comfyui_version"], "0.0-fake")
            got = self.home / "comfyui/output/artpipe/run/step/pass-01_00001_.png"
            self.assertEqual(got.read_bytes(), b"PNG1")
            self.assertFalse((self.home / "comfyui/output/other").exists())
        with mock.patch.multiple(S, LOCAL=False, URL="https://x.example"):
            self.assertEqual(S.start("default", 0)["code"], "comfy_unmanaged")
            self.assertEqual(S.stop()["code"], "comfy_unmanaged")


class ConfigReportingContractTests(Base):
    def test_probes_share_one_request_only_for_matching_url_and_credential(self):
        from diagnostics import Budget

        cfg = self.load(env={})
        for role in ("vision", "judge", "describe"):
            cfg.values.update({f"roles.{role}": role, f"endpoints.{role}.key.env": role.upper(),
                               f"endpoints.{role}.operator": "self", f"endpoints.{role}.operator_host": "sample.invalid",
                               f"endpoints.{role}.type": "openai", f"endpoints.{role}.model": role,
                               f"endpoints.{role}.url": "https://sample.invalid/v1"})
        cfg.origin.update(dict.fromkeys(cfg.values, "test"))
        with mock.patch.dict(os.environ, VISION="one", JUDGE="one", DESCRIBE="two"), \
                mock.patch.object(C, "probe", return_value={"reachable": True}) as probe:
            fetch = C.endpoint_probes(cfg, Budget(), include_comfy=False)
            for role in ("vision", "judge", "describe"):
                self.assertTrue(fetch(C.resolve(role, cfg))["reachable"])
            self.assertEqual(probe.call_count, 2)

    def test_parser_and_schema_keep_install_only_answers_and_endpoint_types(self):
        self.assertIs(C.parse("endpoints.studio.shared_files", "0"), False)
        with self.assertRaisesRegex(ValueError, "must not carry credentials"):
            C.parse("endpoints.studio.url", "https://fixture-user@fixture.invalid/v1")
        with self.assertRaisesRegex(ValueError, "Unknown setting 'roles.unknown'"):
            C.parse("roles.unknown", "studio")
        self.assertEqual(C.parse("downloads", "ask_each_time"), "ask_each_time")
        self.assertEqual(C.parse("model_storage_gb", "0"), 0)
        self.assertEqual(C.parse("model_storage_gb", "1.25"), 1.25)
        self.assertEqual(C.parse("ram_headroom_mib", "4096"), 4096)
        with self.assertRaisesRegex(ValueError, "ram_headroom_mib is a positive integer"):
            C.parse("ram_headroom_mib", "0")
        with self.assertRaisesRegex(ValueError, "downloads is one of yes, no, ask_each_time"):
            C.parse("downloads", "occasionally")
        with self.assertRaisesRegex(ValueError, "model_storage_gb is a number"):
            C.parse("model_storage_gb", "several")
        with self.assertRaisesRegex(ValueError, "is one line of text"):
            C.parse("endpoints.studio.model", "model\nother")
        with self.assertRaisesRegex(ValueError, r"roles\.vision names an endpoint"):
            C.parse("roles.vision", "BadEndpoint")
        with self.assertRaisesRegex(ValueError, "endpoints.comfy is always type comfy"):
            C.parse("endpoints.comfy.type", "openai")
        with self.assertRaisesRegex(ValueError, "local endpoint is built in"):
            C.parse("endpoints.local.type", "openai")
        self.assertEqual(C.parse("endpoints.custom.type", "adapter:fixture"), "adapter:fixture")

        schema = C.json_schema()
        props = schema["properties"]
        self.assertEqual(props["answers"]["properties"]["model_storage_gb"]["oneOf"][0], {"type": "number", "minimum": 0})
        self.assertEqual(props["settings"]["properties"]["roles"]["properties"]["ground"], {"type": ["string", "null"]})
        answers = props["answers"]["properties"]
        self.assertEqual(answers["gpu_device"]["oneOf"][0], {"type": "string", "minLength": 1})
        self.assertEqual(answers["downloads"]["oneOf"][0], {"enum": ["yes", "no", "ask_each_time"]})
        self.assertFalse(props["settings"]["properties"]["roles"]["additionalProperties"])
        end = props["settings"]["properties"]["endpoints"]["additionalProperties"]["properties"]
        self.assertEqual(end["model"], {"type": "string", "minLength": 1})
        self.assertEqual(end["terms"]["properties"]["host"], {"type": "string"})
        self.assertEqual(end["operator_host"], {"type": "string"})
        self.assertEqual(end["key"]["properties"]["path"], {"type": "string"})
        self.assertEqual(props["settings"]["properties"]["ram_headroom_mib"], {"type": "integer", "minimum": 1})
        self.assertIn("Project files may not set downloads, extensions, model_storage_gb, ram_headroom_mib, three_d.",
                      schema["description"])
        self.assertEqual(C.validate({"answers": {"model_storage_gb": 0}, "settings": {"roles": {"ground": None}}}), [])
        self.assertEqual(C.validate({"settings": {"roles": {"madeup": "open"}}}), ["$.settings.roles.madeup: unknown key"])
        self.assertEqual(C.validate({"settings": {"unknown": 1}}), ["$.settings.unknown: unknown key"])

    def test_explain_and_summary_preserve_origins_and_optional_builtin_details(self):
        baseline = self.load(env={})
        self.assertEqual(baseline.get("vlm_max_slots"), 1)
        self.assertEqual(baseline.role("ground"), ("local", "default"))
        self.assertEqual(C.summary(baseline)["endpoints"], {})
        self.assertNotIn("roles_from", C.summary(baseline))
        self.assertTrue(C.on_host(baseline.endpoint("local")))
        self.assertEqual(C.explain("roles.ocr", baseline)["help"], "text reading in lookreview (local model today)")
        self.assertEqual(C.summary(baseline, full=True)["settings"]["vlm_max_slots"], {"value": 1, "from": "default"})
        self.assertEqual(C.summary(baseline, full=True)["endpoints"]["comfy"]["type"], "comfy")
        ground = C.explain("roles.ground", baseline)
        self.assertEqual(ground, {
            "ok": True, "key": "roles.ground", "help": "VLM-grounded segmentation (local models today)",
            "endpoint_types": ["local"], "default": "local", "value": "local", "from": "default",
            "endpoints": ["local"], "set": "./art config --set roles.ground=NAME",
        })
        model_storage = C.explain("model_storage_gb", baseline)
        self.assertEqual(model_storage["help"], "user answer: disk space cap for stored models, GB (./art setup)")
        self.assertEqual(model_storage["from"], "unset")
        self.assertTrue(model_storage["install_only"])
        slots = C.explain("vlm_max_slots", baseline)
        self.assertEqual(slots["help"], "machine-wide cap on concurrent vision requests")
        self.assertEqual(slots["env"], ["ARTPIPE_VLM_MAX_SLOTS"])
        self.assertEqual(next(row for row in C.keys() if row["key"] == "vlm_max_slots")["env"],
                         ["ARTPIPE_VLM_MAX_SLOTS"])
        self.assertEqual(C.explain("endpoints.a.terms.url", baseline)["help"], "fact: the service terms URL")
        self.assertEqual(C.explain("endpoints.a.terms.host", baseline)["help"],
                         "host the acceptance applies to (set automatically)")

        cfg = self.load(env={"COMFY_PORT": "8187", "ARTPIPE_GPU_DEVICE": "unset",
                             "ARTPIPE_VLM_URL": "https://vision.invalid/v1", "ARTPIPE_VLM_MODEL": "fixture",
                             "ARTPIPE_VLM_KEY_PATH": "token.value"})
        report = C.summary(cfg)
        self.assertEqual(report["roles_from"]["describe"], "env:ARTPIPE_VLM_URL (via vision)")
        self.assertEqual(report["endpoints"]["comfy"]["from"], "env:COMFY_PORT")
        self.assertEqual(report["endpoints"]["env"]["model"], "fixture")
        self.assertEqual(cfg.get("endpoints.env.key.path"), "token.value")
        self.assertEqual(cfg.get("gpu_device"), None)
        self.assertEqual(cfg.origin["gpu_device"], "env:ARTPIPE_GPU_DEVICE")
        self.assertEqual(report["endpoints"]["env"]["key"], "none")
        self.assertEqual(C.record(cfg)["endpoints"]["env"]["model"], "fixture")
        with mock.patch.dict(os.environ, TEST_MODEL_KEY="local fixture"):
            keyed = self.load(job={"endpoints.comfy.key.env": "TEST_MODEL_KEY"})
            self.assertEqual(C.summary(keyed)["endpoints"]["comfy"]["key"], "env TEST_MODEL_KEY present")

    def test_settings_layers_report_invalid_values_without_overwriting_key_references(self):
        self.write("data/artpipe/setup.json", {"schema": "artpipe.setup/1", "answers": {
            "model_storage_gb": {"value": 42, "by": "user"},
        }})
        parsed = self.load(env={"ARTPIPE_THREADS": "-2", "ARTPIPE_GPU_DEVICE": "cpu"})
        self.assertEqual(parsed.invalid, [{"key": "threads", "from": "env:ARTPIPE_THREADS", "error": "unparseable value"}])
        self.assertEqual(parsed.get("model_storage_gb"), 42)
        diagnostic = C.problems(parsed, network=False)
        self.assertIn({"code": "setting_invalid", "key": "threads", "fact": "threads from env:ARTPIPE_THREADS unparseable value",
                       "fix": "./art config --explain threads"}, diagnostic)
        cfg = self.load(env={}, job={"unknown_name": 1, "endpoints.studio.operator": "self"})
        self.assertEqual(cfg.invalid, [{"key": "endpoints.studio.operator", "from": "job",
                                        "error": "is recorded only in a settings file, by your user"}])
        self.assertEqual(cfg.unknown, [{"key": "unknown_name", "from": "job"}])

        report = C.store(["model_storage_gb=43", 'defaults.crop.margin={"left": 3}'], home=self.home)
        self.assertTrue(report["ok"])
        self.assertEqual(self.load().get("defaults.crop.margin"), {"left": 3})
        stored = json.loads(C.install_path(self.home).read_text())
        self.assertEqual(stored["answers"]["model_storage_gb"]["value"], 43)
        self.assertNotIn("model_storage_gb", stored["settings"])
        self.assertEqual(stored["settings"]["defaults"]["crop"]["margin"], {"left": 3})
        self.assertEqual(set(stored["by"]), {"defaults.crop.margin"})
        C.store(unset=["defaults.crop.margin"], home=self.home)
        self.assertIsNone(self.load().get("defaults.crop.margin"))
        stored = json.loads(C.install_path(self.home).read_text())
        self.assertNotIn("defaults", stored["settings"])
        cfg = self.load(env={"ARTPIPE_THREADS": "none", "ARTPIPE_GPU_DEVICE": "cpu"})
        self.assertEqual(cfg.get("gpu_device"), "cpu")
        self.assertIn({"key": "threads", "from": "env:ARTPIPE_THREADS", "error": "unparseable value"}, cfg.invalid)

    def test_malformed_file_problems_name_each_layer(self):
        for relative in ("data/artpipe/setup.json", "data/artpipe/extensions/projects/studio/config.json"):
            path = self.write(relative, {})
            path.write_text("{", encoding="utf-8")
        loaded = self.load(project="studio", env={})
        self.assertEqual([(row["key"], row["from"]) for row in loaded.invalid], [
            ("(file)", "install"), ("(file)", "project:studio"),
        ])
        self.assertTrue(all(row["error"].startswith("Cannot read settings file") for row in loaded.invalid))


    def test_key_diagnostics_report_only_reference_and_permissions(self):
        token = self.home / "token.txt"
        token.write_text("  fixture-value\n", encoding="utf-8")
        ref = {"name": "studio", "key": {"file": str(token)}}
        self.assertEqual(C.key_state(ref), "file present")
        self.assertEqual(C.key_state({"name": "studio"}), "none")
        with mock.patch.object(Path, "read_text", side_effect=PermissionError(13, "permission denied")):
            self.assertEqual(C.key_state(ref), "file unreadable")
            with self.assertRaises(C.ConfigProblem) as err:
                C.read_key(ref)
        self.assertEqual(err.exception.as_dict(), {
            "code": "key_unreadable", "key": "endpoints.studio.key.file",
            "fact": "key file token.txt cannot be read (permission denied)", "fix": "fix its permissions",
        })
        token.write_text(" \n", encoding="utf-8")
        with self.assertRaises(C.ConfigProblem) as err:
            C.read_key(ref)
        self.assertEqual((err.exception.code, err.exception.key), ("key_missing", "endpoints.studio.key"))

    def test_http_replies_cannot_echo_the_request_key(self):
        import io
        from urllib.error import HTTPError

        import civitai_cache
        import model_fetch
        import vlm_client

        token = "fake-credential-abcdefghijkl"
        url = "https://test.invalid"
        ep = dict(name="sample", type="openai", model="qwen", url=url, key={"env": "TEST_TOKEN"})
        os.environ["TEST_TOKEN"] = "qwen"
        with mock.patch.object(C.urllib.request, "urlopen", return_value=io.BytesIO(b'{"data":[{"id":"qwen"}]}')):
            self.assertEqual(C.probe(ep, home=self.home)["models"], ["qwen"])
        answer = '{"hat":"none"}'
        reply = {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}
        ok = mock.Mock()
        ok.open.return_value = io.BytesIO(json.dumps(reply).encode())
        with mock.patch.object(C.urllib.request, "build_opener", return_value=ok):
            result = vlm_client.complete(url, "none", dict(model="qwen", temperature=0, max_tokens=8), use_slots=False)
            self.assertEqual(result["text"], answer)

        def refused(req, **kwargs):
            auth = req.get_header("Authorization")
            self.assertEqual(auth, "Bearer " + token)
            body = io.BytesIO(("x" * 285 + auth).encode())
            raise HTTPError(url, 400, auth, {}, body)

        opener = mock.Mock(open=refused)
        with mock.patch.object(C.urllib.request, "build_opener", return_value=opener):
            result = vlm_client.complete(url, token, dict(model="sample", temperature=0, max_tokens=8), use_slots=False)
            self.assertIn("HTTP 400", result["error"])
            self.assertNotIn("fake-", str(result))
            for placeholder in ("none", "qwen"):
                opener.open = mock.Mock(side_effect=HTTPError(url, 401, "denied", {}, io.BytesIO(placeholder.encode())))
                result = vlm_client.complete(url, placeholder, dict(model="sample", temperature=0, max_tokens=8),
                                             use_slots=False)
                self.assertIn("[REDACTED]", result["error"])
            opener.open = mock.Mock(side_effect=HTTPError(url, 401, "bad " + token, {}, io.BytesIO(b"")))     # only the status line says it
            result = vlm_client.complete(url, token, dict(model="sample", temperature=0, max_tokens=8), use_slots=False)
            self.assertIn("HTTP 401: bad [REDACTED]", result["error"])
            opener.open = refused
        with mock.patch.object(model_fetch, "_opener", return_value=opener), \
                mock.patch.object(C.urllib.request, "urlopen", refused):
            with self.assertRaises(HTTPError) as fail:
                model_fetch._http_json(url, token)
            self.assertNotIn(token, str(fail.exception))
            with self.assertRaises(HTTPError) as fail:
                civitai_cache.fetch_entry("models", cache_dir=self.home, token=token, refresh=True, min_interval_s=0)
            self.assertNotIn(token, str(fail.exception))

    def test_model_download_errors_hide_the_key(self):
        import io
        from urllib.error import HTTPError

        import model_fetch

        url = "https://example.invalid/model.safetensors"
        token = "dummy-credential-for-test"
        data = dict(source_url=url, download_url=url, version="1", license=dict(name="example"),
                    suggested_id="test", leaf_name="file.safetensors", provider="hf")
        with mock.patch.object(model_fetch, "_opener") as opener, \
                mock.patch.object(model_fetch, "resolve_reference", return_value=(data, token)):
            read = opener.return_value.open
            read.side_effect = HTTPError(url, 400, token, {}, io.BytesIO())
            with self.assertRaises(RuntimeError) as exc:
                model_fetch.fetch("org/name/file.safetensors", home=self.home, dev=True, reserve_bytes=0)
            self.assertIn("400", str(exc.exception))
            self.assertNotIn(token, str(exc.exception))

    def test_mocked_endpoint_probe_formats_headers_caps_models_and_caches_success(self):
        endpoint = {"name": "fixture", "type": "openai", "url": "https://fixture.invalid/v1", "model": "m000",
                    "key": {"env": "TEST_MODEL_VALUE"}}
        with mock.patch.dict(os.environ, TEST_MODEL_VALUE="mock-value"):
            response = mock.MagicMock()
            response.__enter__.return_value.read.return_value = json.dumps({
                "data": [{"id": f"m{i:03}"} for i in reversed(range(52))],
            }).encode()
            with mock.patch.object(C.urllib.request, "urlopen", return_value=response) as request:
                initial = C.probe(endpoint, home=self.home, fresh=True)
                repeated = C.probe(endpoint, home=self.home)
            request.assert_called_once()
        self.assertEqual(initial, repeated)
        self.assertTrue(initial["reachable"])
        self.assertEqual(initial["models"], [f"m{i:03}" for i in range(50)])
        req = request.call_args.args[0]
        self.assertEqual((req.get_method(), req.full_url, req.get_header("Authorization")),
                         ("GET", "https://fixture.invalid/v1/models", "Bearer mock-value"))
        self.assertEqual(request.call_args.kwargs, {"timeout": C.PROBE_TIMEOUT})
        cache = C._probe_cache(self.home)
        self.assertTrue(cache.is_file())
        self.assertNotIn("mock-value", cache.read_text())
        stored = json.loads(cache.read_text())
        for row in stored.values():
            row.pop("at")
        cache.write_text(json.dumps(stored), encoding="utf-8")
        with (mock.patch.dict(os.environ, TEST_MODEL_VALUE="mock-value"),
              mock.patch.object(C.time, "time", return_value=C.PROBE_TTL + .5),
              mock.patch.object(C.urllib.request, "urlopen", return_value=response) as retry):
            C.probe(endpoint, home=self.home)
        retry.assert_called_once()

    def test_local_memory_release_uses_stub_only_and_never_contacts_a_remote_endpoint(self):
        response = mock.Mock()
        with (mock.patch.object(C, "comfy", return_value={"local": True, "url": "http://fixture.invalid"}) as info,
              mock.patch.object(C.urllib.request, "urlopen", return_value=response) as request):
            self.assertIs(C.free_local_comfy(timeout=2), True)
            req = request.call_args.args[0]
            self.assertEqual((req.get_method(), req.full_url, json.loads(req.data)),
                             ("POST", "http://fixture.invalid/free", {"unload_models": True, "free_memory": True}))
            self.assertEqual(request.call_args.kwargs, {"timeout": 2})
            request.reset_mock()
            info.return_value["local"] = False
            self.assertIs(C.free_local_comfy(), False)
            request.assert_not_called()

    def test_endpoint_diagnostics_and_device_suggestions_keep_separate_causes(self):
        (self.home / "comfyui").mkdir(parents=True, exist_ok=True)
        (self.home / "comfyui/main.py").touch()
        self.endpoint("test", "https://fixture.invalid/v1", location=None, accept=False)
        C.store(["endpoints.test.key.env=MODEL_KEY", "extensions=missing-extensions"], home=self.home)
        cfg = self.load()
        fake_device_problem = {"ok": False, "error": "Select a GPU", "fix_cmd": "./art setup --set gpu_device=cpu --by caller"}
        from urllib.error import URLError
        import host_info

        with (mock.patch.object(C, "probe", side_effect=lambda ep, **kwargs: {
                "reachable": False, "error": "offline",
        } if ep["type"] == "comfy" else {"reachable": True, "status": 500}) as probe,
              mock.patch.object(host_info, "resolve_device", return_value=fake_device_problem)):
            report = C.problems(cfg, devices=[], home=self.home)
            self.assertEqual(probe.call_count, 2)
        by_code = {row["code"]: row for row in report}
        self.assertEqual(by_code["endpoint_unreachable"]["key"], "endpoints.comfy.url")
        self.assertIn("did not answer (offline)", by_code["endpoint_unreachable"]["fact"])
        self.assertIn("./art comfy start", by_code["endpoint_unreachable"]["fix"])
        self.assertTrue(by_code["location_undeclared"]["fact"].startswith("test at fixture.invalid"))
        remote = self.load(job={"endpoints.comfy.url": "https://comfy.invalid"})
        unmanaged = next(row for row in C.problems(remote, network=False) if row["code"] == "comfy_unmanaged")
        self.assertTrue(unmanaged["fact"].startswith("https://comfy.invalid is not the local managed server"))
        self.assertIn("comfyui.lock.json", unmanaged["fix"])
        with mock.patch.dict(os.environ, ARTPIPE_EXTENSIONS="another-missing"):
            empty = C.Config({}, {}, home=self.home)
            self.assertTrue(any(row["code"] == "extensions_missing" for row in C.problems(empty, network=False)))
        self.assertEqual(by_code["endpoint_error"]["fact"], "https://fixture.invalid/v1 answered HTTP 500")
        self.assertIn("check the service", by_code["endpoint_error"]["fix"])
        self.assertEqual(by_code["device_problem"], {"code": "device_problem", "key": "gpu_device",
                                                    "fact": "Select a GPU", "fix": "./art config --set gpu_device=cpu"})
        self.assertEqual(by_code["key_missing"]["key"], "endpoints.test.key.env")
        self.assertEqual(by_code["extensions_missing"]["key"], "extensions")

        with mock.patch.object(C.urllib.request, "urlopen", side_effect=URLError("fixture offline")):
            result = C.probe(cfg.endpoint("test"), home=self.home, fresh=True)
        self.assertFalse(result["reachable"])
        self.assertIn("fixture offline", result["error"])

        with mock.patch.object(C, "probe", return_value={
                "reachable": True, "models": ["other", "fallback"],
        }):
            diagnostic = C.problems(cfg, probe_comfy=False)
        model_problem = next(row for row in diagnostic if row["code"] == "model_not_served")
        self.assertIn("not 'test-model'", model_problem["fact"])

    def test_facts_and_command_keep_local_and_remote_statistics_in_separate_fields(self):
        import argparse
        import comfy_server

        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers()
        opt = C.add_parser(sub)
        self.assertIn("help, type, default and current value of one key", opt.format_help())
        default = self.load(env={})
        with (mock.patch.object(C, "load", return_value=default),
              mock.patch.object(C, "facts", return_value={"devices": ["cpu"], "_device_rows": []}),
              mock.patch.object(C, "problems", return_value=[])):
            schema = C.command(parser.parse_args(["config", "--json-schema"]))
            self.assertEqual(schema["schema"]["$id"], C.SCHEMA)
            role = C.command(parser.parse_args(["config", "--explain", "roles.ground"]))
            self.assertEqual(role["value"], "local")
            short = C.command(parser.parse_args(["config", "--offline"]))
            full = C.command(parser.parse_args(["config", "--offline", "--full"]))
            self.assertNotIn("keys", short)
            self.assertEqual(full["keys"], C.keys())

        cfg = self.load(env={}, project="fixture")
        with mock.patch.object(C, "probe", return_value={"reachable": True, "version": "local-1",
                                                        "stats": {"fixture": True}}) as probe:
            hardware = mock.Mock(return_value={"devices": [{"type": "cpu"}]})
            facts = C.facts(cfg, hardware)
        self.assertEqual(facts["project"], {"name": "fixture", "file": "data/artpipe/extensions/projects/fixture/config.json",
                                            "exists": False})
        self.assertEqual(facts["extensions"], {"path": "data/artpipe/extensions", "exists": False})
        self.assertEqual(facts["comfy"], {"url": C.DEFAULT_COMFY_URL, "managed": True, "shared_files": True,
                                         "reachable": True, "version": "local-1"})
        hardware.assert_called_once_with({"fixture": True})
        probe.assert_called_once()

        remote = self.load(env={}, job={"endpoints.comfy.url": "https://comfy.invalid"})
        with (mock.patch.object(C, "probe", return_value={"reachable": True, "devices": ["fixture-adapter"]}),
              mock.patch.object(comfy_server, "api", side_effect=AssertionError("no unmanaged ComfyUI request"))):
            self.assertEqual(C.facts(remote)["comfy"]["devices"], ["fixture-adapter"])
        invalid = self.load(env={}, job={"roles.generate": "ghost"})
        with mock.patch.object(C, "probe", side_effect=AssertionError("no probe for unresolved endpoint")):
            facts = C.facts(invalid)
        self.assertNotIn("reachable", facts["comfy"])

    def test_config_busy_returns_settings_without_retrying_probe(self):
        import argparse
        import diagnostics
        import threading

        parser = argparse.ArgumentParser()
        C.add_parser(parser.add_subparsers())
        cfg = self.load(env={})
        release = threading.Event()
        self.addCleanup(release.set)
        with (mock.patch.object(diagnostics, "SECONDS", 0.1),
              mock.patch.object(C, "load", return_value=cfg),
              mock.patch.object(C, "probe", side_effect=lambda *a, **kw: release.wait()) as probe):
            report = C.command(parser.parse_args(["config"]))
        self.assertEqual(report["facts"]["comfy"]["probe"], "comfyui_busy")
        self.assertIn("comfyui_busy", {row["code"] for row in report["problems"]})
        probe.assert_called_once()


if __name__ == "__main__":
    unittest.main()
