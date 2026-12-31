"""Exact CPU bench for the configuration core (art_config, vlm_client routing, the ComfyUI address).

Run: ./art bench config   (or python eval/artpipe/blocks/harness.py config). No network, no GPU:
every endpoint is an in-process fake on a free loopback port, and each item runs in its own
temporary runtime home with a cleared environment.

Every item must pass. A misconfiguration item (vars `misconfigured: yes`) passes only when doctor
reports exactly the expected problem codes, each with a fix hint; a correct configuration must report
none. The harness's planted-defect rule (90% catch) is not used: configuration detection must be exact.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest import mock

ROOT = Path(__file__).resolve().parents[4]
for _p in (ROOT / "tools/artpipe", ROOT / "eval/artpipe"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import art_config as C  # noqa: E402
from config_fakes import FakeComfy, FakeOpenAI  # noqa: E402

BLOCK = "config"
CODE = ("tools/artpipe/art_config.py", "tools/artpipe/vlm_client.py", "tools/artpipe/comfy_server.py",
        "tools/artpipe/setup_settings.py", "eval/artpipe/config_fakes.py")
RULE = {"kind": "exact"}
PARALLEL = False
SECRET = "sk-bench-7f3a9c2e11d04b"
GPU0 = [{"name": "Bench GPU", "type": "cuda", "vram_mib": 16384}]
GPU2 = GPU0 + [{"name": "Bench GPU B", "type": "cuda", "vram_mib": 24576}]

VARIABLES = [
    {"name": "misconfigured", "values": ["no", "yes"],
     "why": "doctor must report nothing for a correct configuration and exactly the right codes for a wrong one"},
    {"name": "layer", "values": ["default", "install", "project", "env", "job"],
     "why": "each layer must override the one below it and name itself as the origin; a wrong order silently runs the wrong device or endpoint"},
    {"name": "key_kind", "values": ["answer", "setting", "endpoint", "role"],
     "why": "answers keep the /1 shape for older readers, other settings nest under settings; both must merge identically"},
    {"name": "comfy_form", "values": ["default", "comfy_port", "comfy_url", "both_aliases", "file_url", "https_prefix",
                                      "localhost", "ipv6", "named_endpoint"],
     "why": "three historical address forms must resolve to one address; only plain IPv4 loopback http is managed"},
    {"name": "endpoint_behaviour", "values": ["ok", "wrong_model", "auth", "bad_json", "error", "slow", "down"],
     "why": "doctor must tell a dead, slow, misnamed, unauthorised or broken service apart, with a fix hint"},
    {"name": "key_ref", "values": ["none", "env", "env_missing", "file_plain", "file_json", "path_missing", "file_missing"],
     "why": "keys are read by reference; every failure mode must be named without ever showing the value"},
    {"name": "terms", "values": ["tunnel_undeclared", "self_hosted_accepted", "unrecorded", "accepted", "other_host",
                                 "caller_claim", "job_claim", "comfy_tunnel", "comfy_url_loopback", "comfy_port"],
     "why": "inputs leave the machine only after the user's recorded acceptance for that host; locality is declared, "
            "never inferred from a stored loopback address (a tunnel looks local); ARTPIPE_COMFY_URL on loopback counts as COMFY_PORT"},
    {"name": "file_state", "values": ["missing", "v1", "flat", "v2", "broken_json", "unknown_key", "invalid_value",
                                      "install_only_in_project"],
     "why": "files written by older checkouts and hand edits must load, migrate in place or be reported"},
    {"name": "schema_edit", "values": ["valid", "bad_enum", "unknown_key", "raw_key", "local_endpoint", "below_min", "bad_role"],
     "why": "--json-schema must accept every file the tool writes and reject the edits the loader rejects"},
    {"name": "device", "values": ["single_unset", "multi_unset", "configured_ok", "configured_missing", "auto"],
     "why": "the tool never picks a device: unset multi-GPU and unknown or auto devices are problems"},
    {"name": "routing", "values": ["vision", "judge", "describe_inherits", "judge_off", "judge_down"],
     "why": "each role reaches only its endpoint; a failing role never falls back to another"},
    {"name": "remote_files", "values": ["mirror", "prefix", "skip_other_subfolder", "unsafe_name", "missing_view"],
     "why": "a server that does not share comfyui/output must yield identical local output paths, never paths outside it"},
]


# ---------------------------------------------------------------- helpers

@contextlib.contextmanager
def _home(env=None):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("ARTPIPE_") and k != "COMFY_PORT"}
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        with mock.patch.dict(os.environ, {**clean, "ARTPIPE_HOME": tmp, **(env or {})}, clear=True):
            yield home


def _write(home, rel, doc):
    p = home / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    return p


def _check(name, value, op, limit, unit=""):
    return {"name": name, "value": value, "op": op, "limit": limit, **({"unit": unit} if unit else {})}


def _problem_checks(probs, expected):
    real = sorted({p["code"] for p in probs if p.get("severity") != "fact"})
    return [_check("code_match", int(real == sorted(set(expected))), ">=", 1),
            _check("fix_missing", sum(1 for p in probs if not p.get("fix")), "<=", 0, "problems")]


def _secret_check(home, *texts):
    blob = "\n".join(texts)
    for p in home.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".jsonl", ".tmp", ".md"):
            blob += p.read_text(errors="replace")
    return _check("secret_hidden", blob.count(SECRET), "<=", 0, "occurrences")


def _ep(name, url, model="test-model", **extra):
    out = {f"endpoints.{name}.type": "openai", f"endpoints.{name}.url": url, f"endpoints.{name}.model": model}
    out.update({f"endpoints.{name}.{k}": v for k, v in extra.items()})
    return out


def _declare(name, url, model="test-model", *, location="self-hosted", accept=True, role="vision", **extra):
    """Write an endpoint to the install file and record the user's acceptance, as a caller would."""
    pairs = {**_ep(name, url, model, **extra), **({f"endpoints.{name}.location": location} if location else {}),
             **({f"roles.{role}": name} if role else {})}
    C.store([f"{k}={v}" for k, v in pairs.items()])
    if accept:
        C.store([f"endpoints.{name}.terms.accepted_by=user"], by="user")


# ---------------------------------------------------------------- items

def items(cases, ctx):
    def item(variant, kind, vars, expect="pass", **params):
        vars = {**vars, "misconfigured": "yes" if expect == "fail" else "no"}
        return {"case": "-", "variant": variant, "engine": "cpu", "vars": vars, "expect": "pass",
                "params": {"kind": kind, **params}}

    # precedence: every key kind through every layer
    for kk, key, vals in (("answer", "vlm_max_slots", [1, 2, 3, 4, 5]),
                          ("setting", "threads", [None, 2, 3, 4, 5]),
                          ("endpoint", "endpoints.comfy.url", ["http://127.0.0.1:8188", "http://127.0.0.1:8201",
                                                               "http://127.0.0.1:8202", "http://127.0.0.1:8203",
                                                               "http://127.0.0.1:8204"]),
                          ("role", "roles.judge", [None, "a", "b", "c", "d"])):
        for depth, layer in enumerate(("default", "install", "project", "env", "job")):
            yield item(f"precedence_{kk}_{layer}", "precedence", {"layer": layer, "key_kind": kk},
                       key=key, values=vals, depth=depth)
    # ComfyUI address forms
    forms = {"default": ({}, {}, ("http", "127.0.0.1", 8188, "", True, True)),
             "comfy_port": ({"COMFY_PORT": "8190"}, {}, ("http", "127.0.0.1", 8190, "", True, True)),
             "comfy_url": ({"ARTPIPE_COMFY_URL": "http://10.0.0.5:8188"}, {}, ("http", "10.0.0.5", 8188, "", False, False)),
             "both_aliases": ({"COMFY_PORT": "8190", "ARTPIPE_COMFY_URL": "http://127.0.0.1:8191"}, {},
                              ("http", "127.0.0.1", 8191, "", True, True)),
             "file_url": ({}, {"endpoints": {"comfy": {"url": "http://127.0.0.1:8192"}}}, ("http", "127.0.0.1", 8192, "", True, True)),
             "https_prefix": ({}, {"endpoints": {"comfy": {"url": "https://gpu.example.com/comfy/"}}},
                              ("https", "gpu.example.com", 443, "/comfy", False, False)),
             "localhost": ({"ARTPIPE_COMFY_URL": "http://localhost:8193"}, {}, ("http", "localhost", 8193, "", True, True)),
             "ipv6": ({"ARTPIPE_COMFY_URL": "http://[::1]:8194"}, {}, ("http", "::1", 8194, "", False, False)),
             "named_endpoint": ({}, {"roles": {"generate": "desk"}, "endpoints": {"desk": {"type": "comfy",
                                    "url": "http://127.0.0.1:8195", "shared_files": False}}},
                                ("http", "127.0.0.1", 8195, "", True, False))}
    for form, (env, settings, want) in forms.items():
        yield item(f"comfy_{form}", "comfy_form", {"comfy_form": form}, env=env, settings=settings, want=list(want))
    # endpoint behaviours (doctor probes)
    for mode, code in (("ok", None), ("wrong_model", "model_not_served"), ("auth", "key_rejected"),
                       ("bad_json", "endpoint_unreachable"), ("error", "endpoint_error"), ("slow", "endpoint_probe_timeout"),
                       ("down", "endpoint_unreachable")):
        yield item(f"probe_{mode}", "probe", {"endpoint_behaviour": mode}, "fail" if code else "pass",
                   mode=mode, code=code)
    # key references
    for ref, code in (("none", None), ("env", None), ("env_missing", "key_missing"), ("file_plain", None),
                      ("file_json", None), ("path_missing", "key_unreadable"), ("file_missing", "key_missing")):
        yield item(f"key_{ref}", "key", {"key_ref": ref}, "fail" if code else "pass", ref=ref, code=code)
    # terms
    for terms, codes in (("tunnel_undeclared", ["location_undeclared", "terms_unrecorded"]),
                         ("self_hosted_accepted", []), ("unrecorded", ["terms_unrecorded"]), ("accepted", []),
                         ("other_host", ["terms_unrecorded"]), ("caller_claim", ["terms_unrecorded"]),
                         ("job_claim", ["setting_invalid", "terms_unrecorded"]),
                         ("comfy_tunnel", ["location_undeclared", "terms_unrecorded"]),
                         ("comfy_url_loopback", []), ("comfy_port", [])):
        yield item(f"terms_{terms}", "terms", {"terms": terms}, "fail" if codes else "pass", terms=terms, codes=codes)
    # files
    for state, code in (("missing", None), ("v1", None), ("flat", None), ("v2", None), ("broken_json", "setting_invalid"),
                        ("unknown_key", "setting_unknown"), ("invalid_value", "setting_invalid"),
                        ("install_only_in_project", "setting_invalid")):
        yield item(f"file_{state}", "file", {"file_state": state}, "fail" if code else "pass", state=state, code=code)
    for var, val in (("ARTPIPE_VLM_MAX_SLOTS", "many"), ("COMFY_PORT", "99999"), ("ARTPIPE_GPU_DEVICE", "auto")):
        yield item(f"env_invalid_{var}", "env_invalid", {"file_state": "invalid_value", "layer": "env"}, "fail",
                   var=var, val=val, code="setting_invalid")
    # role resolution misconfigurations
    for name, job, code in (("unknown_endpoint", {"roles.vision": "ghost"}, "endpoint_unknown"),
                            ("vision_on_comfy", {"roles.vision": "comfy"}, "provider_unsupported"),
                            ("caption_on_openai", {"roles.caption": "e", **_ep("e", "http://127.0.0.1:9/v1")},
                             "provider_unsupported"),
                            ("no_model", {"roles.vision": "e", "endpoints.e.type": "openai",
                                          "endpoints.e.url": "http://127.0.0.1:9/v1"}, "endpoint_incomplete"),
                            ("generate_unknown", {"roles.generate": "ghost"}, "endpoint_unknown")):
        yield item(f"role_{name}", "role", {"key_kind": "role"}, "fail", job=job, code=code)
    # schema
    for edit in ("valid", "bad_enum", "unknown_key", "raw_key", "local_endpoint", "below_min", "bad_role"):
        yield item(f"schema_{edit}", "schema", {"schema_edit": edit}, edit=edit)
    # devices
    for dev, devices, value, code in (("single_unset", GPU0, None, None), ("multi_unset", GPU2, None, "multi_gpu_unconfigured"),
                                      ("configured_ok", GPU2, "cuda:1", None),
                                      ("configured_missing", GPU0, "cuda:3", "configured_device_missing"),
                                      ("auto", GPU0, "auto", "setting_invalid")):
        yield item(f"device_{dev}", "device", {"device": dev}, "fail" if code else "pass",
                   devices=devices, value=value, code=code)
    # routing through vlm_client
    for route in ("vision", "judge", "describe_inherits", "judge_off", "judge_down"):
        yield item(f"route_{route}", "route", {"routing": route}, route=route)
    # remote file exchange
    for rf in ("mirror", "prefix", "skip_other_subfolder", "unsafe_name", "missing_view"):
        yield item(f"remote_{rf}", "remote", {"remote_files": rf}, rf=rf)
    # extensions folder elsewhere / missing
    yield item("extensions_elsewhere", "extensions", {"layer": "env"}, missing=False)
    yield item("extensions_missing", "extensions", {"layer": "env"}, "fail", missing=True, code="extensions_missing")


# ---------------------------------------------------------------- runners

def run(item, ctx):
    p = item["params"]
    with FakeComfy() as comfy:
        # COMFY_PORT names a server on this host, so the shared fake needs no declaration or terms
        base_env = {"COMFY_PORT": str(comfy.port)} if p["kind"] not in ("comfy_form", "remote") else {}
        with _home(base_env) as home:
            return globals()["_" + p["kind"]](p, home, comfy)


def _precedence(p, home, comfy):
    key, vals, depth = p["key"], p["values"], p["depth"]
    env = {}
    if key in C.ANSWER_KEYS:
        install = {"answers": {key: {"value": vals[1], "by": "caller"}}}
        project = {"answers": {key: {"value": vals[2]}}}
    else:
        install, project = {"settings": C._unflatten({key: vals[1]})}, {"settings": C._unflatten({key: vals[2]})}
    env_var = {"vlm_max_slots": "ARTPIPE_VLM_MAX_SLOTS", "threads": "ARTPIPE_THREADS",
               "endpoints.comfy.url": "ARTPIPE_COMFY_URL"}.get(key)
    os.environ.pop("COMFY_PORT", None)   # the precedence item owns the address
    if depth >= 1:
        _write(home, "data/artpipe/setup.json", install)
    if depth >= 2:
        _write(home, "data/artpipe/extensions/projects/g/config.json", project)
    if depth >= 3:
        if env_var:
            os.environ[env_var] = str(vals[3])
        else:   # roles have no env alias except through ARTPIPE_VLM_URL (endpoint "env")
            os.environ.update(ARTPIPE_VLM_URL="http://127.0.0.1:9/v1", ARTPIPE_VLM_MODEL="m")
            vals = vals[:3] + ["env"] + vals[4:]
    job = {key: vals[4]} if depth >= 4 else None
    cfg = C.load(project="g" if depth >= 2 else None, job=job)
    want_origin = ["default", "install", "project:g", f"env:{env_var or 'ARTPIPE_VLM_URL'}", "job"][depth]
    if key.startswith("roles."):
        got, origin = cfg.role(key.split(".")[1])
    elif key == "endpoints.comfy.url":
        got, origin = C.comfy(cfg)["url"], cfg.origin.get(key, "default")
    else:
        got, origin = cfg.get(key), cfg.origin.get(key, "default")
    return {"checks": [_check("value_match", int(got == vals[depth]), ">=", 1),
                       _check("origin_match", int(origin == want_origin), ">=", 1)], "got": [got, origin]}


def _comfy_form(p, home, comfy):
    os.environ.update(p["env"])
    if p["settings"]:
        _write(home, "data/artpipe/setup.json", {"schema": C.SCHEMA, "settings": p["settings"]})
    info = C.comfy(C.load())
    got = [info["scheme"], info["host"], info["port"], info["prefix"], info["local"], info["shared_files"]]
    return {"checks": [_check("address_match", int(got == p["want"]), ">=", 1)], "got": got}


def _probe(p, home, comfy):
    if p["mode"] == "down":
        url = "http://127.0.0.1:9/v1"
        srv = contextlib.nullcontext()
    else:
        srv = FakeOpenAI(p["mode"] if p["mode"] != "slow" else "ok", delay=1.5 if p["mode"] == "slow" else 0)
    with srv as s, mock.patch.object(C, "PROBE_TIMEOUT", 1.0):
        _declare("f", s.url if s else url)
        probs = C.problems(C.load(), fresh=True)
    codes = [x["code"] for x in probs]
    if p["code"] == "endpoint_probe_timeout":
        # A probe timeout is a fact with partial results, not a problem with a fix.
        return {"checks": [_check("code_match", int(codes == [p["code"]]), ">=", 1)], "codes": codes}
    return {"checks": _problem_checks(probs, [p["code"]] if p["code"] else []), "codes": codes}


def _key(p, home, comfy):
    ref = p["ref"]
    kf = home / "secret.json"
    with FakeOpenAI(key=SECRET if ref in ("env", "file_plain", "file_json") else None) as srv:
        extra = {}
        if ref in ("env", "env_missing"):
            extra["key.env"] = "BENCH_KEY"
            if ref == "env":
                os.environ["BENCH_KEY"] = SECRET
        elif ref == "file_plain":
            kf.write_text(SECRET + "\n")
            extra["key.file"] = str(kf)
        elif ref in ("file_json", "path_missing"):
            kf.write_text(json.dumps({"vision": {"key": SECRET}}))
            extra.update({"key.file": str(kf), "key.path": "vision.key" if ref == "file_json" else "vision.nope"})
        elif ref == "file_missing":
            extra["key.file"] = str(home / "nope.json")
        _declare("f", srv.url, **extra)
        cfg = C.load()
        probs = C.problems(cfg, fresh=True)
        out = json.dumps([C.summary(cfg, full=True), probs, C.explain("endpoints.f.key.file", cfg), C.record(cfg)])
        sent = [r["auth"] for r in srv.requests]
        kf.unlink(missing_ok=True)   # the key file itself is the user's, not an output
        checks = _problem_checks(probs, [p["code"]] if p["code"] else [])
        checks.append(_secret_check(home, out))
        if ref in ("env", "file_plain", "file_json"):
            checks.append(_check("key_sent", int(sent and sent[-1] == "Bearer " + SECRET), ">=", 1))
    return {"checks": checks}


def _terms(p, home, comfy):
    t = p["terms"]
    refused, job = 0, None
    if t in ("comfy_tunnel", "comfy_url_loopback", "comfy_port"):
        os.environ.pop("COMFY_PORT", None)
        os.environ.pop("ARTPIPE_COMFY_URL", None)
        if t == "comfy_tunnel":   # a stored port-forward to a remote server answers on loopback
            C.store(["endpoints.comfy.url=http://127.0.0.1:18188"])
        elif t == "comfy_url_loopback":   # the variable means the same as COMFY_PORT
            os.environ.update(ARTPIPE_COMFY_URL="http://127.0.0.1:18188")
        else:
            os.environ.update(COMFY_PORT="8190")
        probs = C.problems(C.load(), network=False)
        info = C.comfy(C.load())
        blocked = int(not info["terms_ok"])
        checks = _problem_checks(probs, p["codes"])
        checks.append(_check("request_gate_agrees", int(blocked == bool(p["codes"])), ">=", 1))
        return {"checks": checks}
    url = {"tunnel_undeclared": "http://127.0.0.1:18080/v1", "self_hosted_accepted": "http://127.0.0.1:18080/v1"}.get(
        t, "https://vlm.example.com/v1")
    _declare("s", url, location=None if t == "tunnel_undeclared" else
             "self-hosted" if t == "self_hosted_accepted" else "third-party",
             accept=t in ("accepted", "other_host", "self_hosted_accepted"))
    if t == "other_host":
        C.store(["endpoints.s.url=https://other.example.com/v1"])
    if t == "caller_claim":
        try:
            C.store(["endpoints.s.terms.accepted_by=user"])
        except ValueError:
            refused = 1
    if t == "job_claim":
        job = {"endpoints.s.terms.accepted_by": "user", "endpoints.s.terms.host": "vlm.example.com"}
    probs = C.problems(C.load(job=job), network=False)
    checks = _problem_checks(probs, p["codes"])
    if t == "caller_claim":
        checks.append(_check("caller_refused", refused, ">=", 1))
    import vlm_client
    blocked = 0
    try:
        vlm_client.endpoint("vision")
    except C.ConfigProblem as exc:
        blocked = int(exc.code == "terms_unrecorded")
    checks.append(_check("request_gate_agrees", int(blocked == bool("terms_unrecorded" in p["codes"])), ">=", 1))
    return {"checks": checks}


def _file(p, home, comfy):
    s = p["state"]
    path = home / "data/artpipe/setup.json"
    docs = {"v1": {"schema": "artpipe.setup/1", "answers": {"downloads": {"value": "yes", "by": "user", "at": "t"},
                                                            "gpu_device": {"value": "cpu", "by": "caller"}}},
            "flat": {"downloads": "no", "model_storage_gb": 40},
            "v2": {"schema": C.SCHEMA, "answers": {"downloads": {"value": "yes"}}, "settings": {"threads": 3}},
            "broken_json": "{not json",
            "unknown_key": {"settings": {"colour": "red"}},
            "invalid_value": {"settings": {"threads": 0}}}
    project = None
    if s in docs:
        _write(home, "data/artpipe/setup.json", docs[s])
    if s == "install_only_in_project":
        _write(home, "data/artpipe/extensions/projects/g/config.json", {"answers": {"model_storage_gb": {"value": 9999}}})
        project = "g"
    cfg = C.load(project=project)
    probs = C.problems(cfg, network=False)
    checks = _problem_checks(probs, [p["code"]] if p["code"] else [])
    if s in ("v1", "flat", "v2"):
        want = {"v1": ("downloads", "yes"), "flat": ("model_storage_gb", 40), "v2": ("threads", 3)}[s]
        checks.append(_check("value_kept", int(cfg.get(want[0]) == want[1]), ">=", 1))
        C.store(["roles.judge=off"])
        doc = json.loads(path.read_text())
        import setup_settings
        old_reader = setup_settings.load(home)
        checks.append(_check("migrated_valid", int(doc["schema"] == C.SCHEMA and not C.validate(doc)), ">=", 1))
        checks.append(_check("old_reader_agrees", int(old_reader.get(want[0], cfg.get(want[0])) == want[1]), ">=", 1))
    if s == "install_only_in_project":
        checks.append(_check("cap_not_raised", int(cfg.get("model_storage_gb") is None), ">=", 1))
    return {"checks": checks}


def _env_invalid(p, home, comfy):
    os.environ[p["var"]] = p["val"]
    probs = C.problems(C.load(), network=False)
    return {"checks": _problem_checks(probs, [p["code"]])}


def _role(p, home, comfy):
    probs = C.problems(C.load(job=p["job"]), network=False)
    return {"checks": _problem_checks(probs, [p["code"]])}


def _schema(p, home, comfy):
    e = p["edit"]
    if e == "valid":
        C.store(["downloads=yes", "model_storage_gb=80", "threads=4", "roles.vision=s", "endpoints.s.type=openai",
                 "endpoints.s.url=https://x.example/v1", "endpoints.s.model=m", "endpoints.s.key.file=~/k.json",
                 "endpoints.s.key.path=a.b", "endpoints.comfy.url=http://127.0.0.1:8188", "gpu_device=cpu"])
        C.store(["endpoints.s.terms.accepted_by=user"], by="user")
        doc = json.loads((home / "data/artpipe/setup.json").read_text())
        return {"checks": [_check("schema_errors", len(C.validate(doc)), "<=", 0)]}
    docs = {"bad_enum": {"answers": {"downloads": "maybe"}},
            "unknown_key": {"settings": {"colour": "red"}},
            "raw_key": {"settings": {"endpoints": {"s": {"key": SECRET}}}},
            "local_endpoint": {"settings": {"endpoints": {"local": {"type": "openai"}}}},
            "below_min": {"settings": {"threads": 0}},
            "bad_role": {"settings": {"roles": {"painter": "s"}}}}
    doc = docs[e]
    schema_rejects = bool(C.validate(doc))
    _write(home, "data/artpipe/setup.json", doc)
    loader_rejects = bool(C.problems(C.load(), network=False))
    return {"checks": [_check("schema_rejects", int(schema_rejects), ">=", 1),
                       _check("loader_agrees", int(loader_rejects == schema_rejects), ">=", 1)]}


def _device(p, home, comfy):
    if p["value"]:
        _write(home, "data/artpipe/setup.json", {"answers": {"gpu_device": {"value": p["value"]}}})
    probs = C.problems(C.load(), network=False, devices=p["devices"])
    return {"checks": _problem_checks(probs, [p["code"]] if p["code"] else [])}


def _route(p, home, comfy):
    import vlm_client
    r = p["route"]
    with FakeOpenAI(reply="from-vision") as v, FakeOpenAI(reply="from-judge") as j:
        _declare("v", v.url)
        _declare("j", j.url if r != "judge_down" else "http://127.0.0.1:9/v1", role=None if r == "judge_off" else "judge")
        role = {"vision": "vision", "judge": "judge", "describe_inherits": "describe", "judge_off": "judge",
                "judge_down": "judge"}[r]
        got, err = None, None
        try:
            with vlm_client.use_role(role):
                got = vlm_client.ask("q", [], cache=False, timeout=2)
        except Exception as exc:   # judge_off and judge_down must fail, not fall back
            err = getattr(exc, "code", type(exc).__name__)
        want = {"vision": "from-vision", "judge": "from-judge", "describe_inherits": "from-vision"}.get(r)
        stray = len(v.requests) if role == "judge" else len(j.requests)
    checks = [_check("routed", int(got == want and (want is not None or err is not None)), ">=", 1),
              _check("no_fallback", stray, "<=", 0, "requests")]
    return {"checks": checks, "error_code": err}


def _remote(p, home, comfy):
    import comfy_server as S
    rf = p["rf"]
    sub = "artpipe/run1/step"
    files = {"pass-01_00001_.png": b"\x89PNG-bench"}
    outputs = {"p1": {sub: dict(files), "artpipe/other": {"x.png": b"x"}}}
    if rf == "unsafe_name":
        outputs["p1"][sub]["../escape.png"] = b"bad"
    prefix = "/comfy" if rf == "prefix" else ""
    with FakeComfy(outputs=outputs, prefix=prefix) as srv:
        if rf == "missing_view":
            srv.outputs = {"p1": {sub: dict(files)}}
            real = srv._handle

            def drop_view(h, body):
                if h.path.startswith("/view"):
                    srv._gate(h, body)
                    h._send(404, {"error": "gone"})
                    return
                real(h, body)
            srv._handle = drop_view
        # a loopback fake stands in for a server with its own folders, so it declares shared_files false
        info = C.comfy(C.load(job={"endpoints.comfy.url": srv.url, "endpoints.comfy.shared_files": False}))
        err = None
        with mock.patch.multiple(S, COMFY=info, PORT=info["port"], SHARED_FILES=info["shared_files"], ROOT=home):
            try:
                n = S.mirror_outputs("p1", sub)
            except RuntimeError as exc:
                n, err = -1, str(exc)
    out = home / "comfyui/output"
    written = sorted(x.relative_to(home).as_posix() for x in home.rglob("*") if x.is_file() and "output" in x.parts)
    escaped = int(any(not (home / w).resolve().is_relative_to(out) for w in written))
    if rf == "missing_view":
        return {"checks": [_check("missing_reported", int(n == -1 and "/view 404" in (err or "")), ">=", 1),
                           _check("no_partial_files", len([w for w in written if w.endswith(".png")]), "<=", 0)]}
    ok = (out / sub / "pass-01_00001_.png").read_bytes() == files["pass-01_00001_.png"] if n >= 1 else False
    return {"checks": [_check("files_match", int(ok and n == 1), ">=", 1),
                       _check("other_subfolders_skipped", int(not (out / "artpipe/other").exists()), ">=", 1),
                       _check("escaped_files", escaped, "<=", 0)], "written": written}


def _extensions(p, home, comfy):
    with tempfile.TemporaryDirectory() as ext:
        target = Path(ext) / ("absent" if p["missing"] else "")
        os.environ.update(ARTPIPE_EXTENSIONS=str(target))
        if not p["missing"]:
            _write(target, "projects/g/config.json", {"settings": {"threads": 7}})
        cfg = C.load(project=None if p["missing"] else "g")
        probs = C.problems(cfg, network=False)
        checks = _problem_checks(probs, [p["code"]] if p.get("code") else [])
        if not p["missing"]:
            checks.append(_check("project_read", int(cfg.get("threads") == 7), ">=", 1))
    return {"checks": checks}
