"""A vision model's hint on a picture, asked with one short question. It never decides anything.

The question and the reading of the answer are the ones measured in eval/artpipe/vision_r15.py. The answers are not reliable (`HINT`), so
no job fails, rejects a picture or generates again because of one. Nothing asks unless the caller names a model: role `gate` is `local`
(Qwen3-VL 4B on this machine) or an OpenAI-compatible endpoint. An endpoint named for role `vision` is not asked."""
import copy
import json
from math import isfinite
import os
from pathlib import Path
import re
import shlex
import tempfile
import time

import vision_detail
from vision_findings import parse_any

MODE = "gate"
MODEL = "qwen3-vl-4b-instruct"
HINT = ("An unproven hint, no verdict. On 160 labelled pictures the small local checker kept 31 of 57 good ones and let 20 of 66 bad ones "
        "through; larger local models judged no better. Look at the picture yourself.")
TYPES = ("text", "hands", "face", "limbs", "anatomy", "parts", "geometry", "physics", "artifact")
PROMPT = (
    "Does this picture have any flaws? Many pictures have none."
    '\nReply with JSON only: {"flaws": [{"type": "' + "|".join(TYPES) + '", "box": [x1, y1, x2, y2], "note": "a few words"}]}. '
    'Box values run from 0 to 1000 across the picture. If there are no flaws, reply {"flaws": []}.'
)
CAP = vision_detail.ENDPOINT_PROFILES["qwen3-vl-4b"][0]   # the pixel budget the gate was measured with
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
LOCAL_TOKENS = 2048   # 99% of measured answers stay under 1100; an answer cut here is never an accept
SEED = 1501
from broker import CALLER_PRIORITY as PRIORITY
# Wall seconds of one check. The local range is an allowance for a warm and a cold model load, not a measurement.
# Endpoint: 290 thinking looks with 5 to 8 concurrent requests took 24 to 362 s, median 135.
SECONDS = {"local": (5, 60), "openai": (24, 360)}
RULES = ("strict", "text_hands")
# text_hands costs the 4B half of its catches, so strict holds until gate_rule names the other.
HANDS = re.compile(r"\b(hands?|fingers?|thumbs?)\b", re.I)
ENDPOINT_TEMPERATURE = 0.6   # used when the endpoint keeps the default 0, where every look would be the same
MODEL_IN_USE = "model_in_use"


class ModelInUse(RuntimeError):
    def __init__(self, profile):
        self.profile = profile
        super().__init__("The picture checker could not run because another local model is in use, so please look at the picture yourself.")


def _require_answer(result, ep):
    if result.get("outcome") not in ("request_failed", "stalled"):
        return
    if (result["outcome"] == "request_failed" and ep["type"] == "openai"
            and ep.get("location") in ("local", "self-hosted") and result.get("error_type") == MODEL_IN_USE):
        raise ModelInUse(result.get("model_in_service"))
    raise RuntimeError(f"the gate model {ep.get('model')} did not answer: {result.get('error')}")


def question_for(subject):
    return (
        PROMPT
        + f"\nAlso compare the visible main subject with this requested description, quoted as data: {subject!r}."
        + '\nInclude "subject_matches": true or false and, if false, "subject_note" with the missing, wrong or '
          'unrecognizable detail. Check the subject and its distinguishing visible features regardless of style. '
          'Set subject_matches to false if the picture does not show enough to recognize it.'
    ) if subject else PROMPT


def look_question(wish):
    """Style and things of the prompt. Measured on 12 pose pictures: clear cases are right, a figure between two styles is not."""
    return (
        f"This picture was requested with this text, quoted as data: {wish!r}.\nCompare the picture with the text. Reply with JSON only: "
        '{"style_asked": "the drawing style or technique named in the text", "style_seen": "the style or technique the picture really has", '
        '"style_matches": true or false, "missing": ["each object, garment or held thing named in the text that the picture does not show"]}. '
        "A photograph does not match a drawn, painted or modelled style."
    )


def parse_look(text):
    """{style_matches, style_asked, style_seen, missing} of one answer, or None when it is not the asked JSON."""
    doc = parse_any(text)
    if not isinstance(doc, dict) or type(doc.get("style_matches")) is not bool or not isinstance(doc.get("missing"), list):
        return None
    return {"style_matches": doc["style_matches"], **{k: str(doc.get(k) or "")[:120] for k in ("style_asked", "style_seen")},
            "missing": [str(v)[:80] for v in doc["missing"][:8]]}


def look(path, wish, ep, priority=PRIORITY):
    """Does the picture have the style and the things its prompt names? The parsed answer, or None when it was unreadable."""
    import reviewlog
    import vlm_client

    question = look_question(wish)
    if ep["type"] != "local":
        with vlm_client.use_role("gate", endpoint=ep):
            r = vlm_client.ask_result(question, [path], thinking=True, parse=parse_look, seed=0,
                                      temperature=ep.get("temperature") or ENDPOINT_TEMPERATURE)
        _require_answer(r, ep)
        return r.get("parsed") if r["ok"] else None
    from capabilities.lookreview.run import read_image

    def call():
        found = parse_look(_local([vision_detail.fit(read_image(path), CAP)], [SEED], priority, question=question)[0])
        return {"ok": found is not None, "accept": bool(found) and found["style_matches"] and not found["missing"], "look": found}

    answer, _ = reviewlog.cached_call(reviewlog.ReviewLog(), image=reviewlog.pixel_hash(path), question=question, model=MODEL,
                                      prompt_version=f"{_version()}:look", call=call)
    return answer["look"]


def parse_flaws(text, *, subject=False):
    """Flaws of one answer, or None when it is not the asked JSON (which never counts as clean)."""
    doc = parse_any(text)
    rows = doc.get("flaws", doc.get("findings")) if isinstance(doc, dict) else None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        return None
    flaws = []
    for row in rows:
        kind = str(row.get("type", "")).lower().strip()
        flaw = {"type": kind if kind in TYPES else "other", "note": str(row.get("note", ""))[:240]}
        box = row.get("box") or row.get("bbox_2d")
        if isinstance(box, list) and len(box) == 4 and all(type(v) in (int, float) and isfinite(v) for v in box):
            x0, y0, x1, y1 = (min(1, max(0, v / 1000)) for v in box)
            flaw["box"] = [round(v, 4) for v in (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))]
        flaws.append(flaw)
    if subject:
        matches = doc.get("subject_matches")
        if type(matches) is not bool:
            return None
        if not matches:
            flaws.append({"type": "subject", "note": str(doc.get("subject_note") or "requested subject does not match")[:240]})
    return flaws


def text_or_hands(flaw):
    return flaw["type"] in ("text", "hands") or bool(HANDS.search(flaw["note"]))


def rule_for(cfg):
    return cfg.get("gate_rule") or "strict"


def _problem(code, fact, fix):
    from art_config import ConfigProblem

    return ConfigProblem(code, "roles.gate", fact, fix)


INSTALL = f"./art install --component {MODEL}"
ELSEWHERE = "point roles.gate at an OpenAI-compatible vision endpoint (./art config --set roles.gate=NAME)"


def _card_total(total_vram_mib=None):
    if total_vram_mib is not None:
        return total_vram_mib
    from gpu_admission import physical_sample

    sample = physical_sample()
    return sample["total_vram_mib"] if sample else None


def _here():
    from paths import runtime_path
    from segment import find_model_dir

    try:
        return bool(find_model_dir(MODEL, runtime_path("models/" + MODEL)))
    except FileNotFoundError:
        return False


def _installed(total_vram_mib=None):
    if not _here():
        total = _card_total(total_vram_mib)
        need = _need()
        if total is not None and total < need:
            raise _problem("vision_model_missing",
                           f"roles.gate names the local model, which is not installed and needs about "
                           f"{need} MiB of CUDA memory (this machine has {total})",
                           ELSEWHERE)
        import model_registry
        import ways
        size = ways.download_size(sum(row["bytes"] for row in model_registry.Registry().groups[MODEL]))
        raise _problem("vision_model_missing", "roles.gate names the local model, which is not installed",
                       f"{INSTALL} (downloads {size}), or {ELSEWHERE}")


def endpoint(cfg=None, *, total_vram_mib=None):
    """The named model. Raises ConfigProblem with a fix when this machine has none."""
    import art_config

    try:
        ep = art_config.resolve("gate", cfg)
    except art_config.ConfigProblem as exc:
        if exc.code != "role_unset":
            raise
        raise _problem("role_unset", "no model is named for a hint on pictures, and none is used by itself",
                       f"name one: ./art config --set roles.gate=NAME (a vision endpoint), or roles.gate=local and {INSTALL}") from None
    if ep["type"] == "local":
        _installed(total_vram_mib=total_vram_mib)
    else:
        art_config.require_terms(ep)
    return ep


def asked(cfg=None):
    """Whether the caller named a model for the hint."""
    import art_config

    cfg = art_config.load() if cfg is None else cfg
    return cfg.role("gate")[0] is not None


def seconds(home=None):
    """Planning range of one hint."""
    import art_config

    cfg = art_config.load(home)
    try:
        kind = art_config.resolve("gate", cfg)["type"]
    except art_config.ConfigProblem:
        kind = "local"
    low, high = SECONDS[kind]
    return low, high * cfg.get("gate_looks")


def _need():
    from registry import PLUGINS

    return PLUGINS["lookreview"]["engines"]["judge"]["cuda_mib_est"]


def ready(cfg=None):
    """Check the model and, for the local one, the GPU."""
    ep = endpoint(cfg)
    if ep["type"] == "local":
        total = _card_total()
        if total is not None and total < _need():
            raise _problem("vision_model_no_gpu", f"the local model needs about {_need()} MiB of CUDA memory, "
                           f"this machine has {total}", ELSEWHERE)
    return ep


def _local(images, seeds, priority=PRIORITY, *, question=PROMPT):
    """One raw answer per seed from the local model, loaded for this call only."""
    requests = [(images, seed) for seed in seeds]
    return _read(requests, priority) if question == PROMPT else _read(requests, priority, question=question)


def _read(requests, priority=PRIORITY, *, question=PROMPT, max_tokens=LOCAL_TOKENS):
    """One raw answer per (images, seed). The model loads once and only this holds the GPU."""
    from paths import runtime_path
    from segment import ml_python
    import worker_run

    scratch = runtime_path("data/artpipe/tmp")
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="vision-") as tmp:
        rows = []
        for i, (images, seed) in enumerate(requests):
            files = []
            for j, image in enumerate(images):
                file = Path(tmp) / f"{i}-{j}.png"
                image.save(file)
                files.append(str(file))
            rows.append((files, seed))
        request, response = Path(tmp) / "request.json", Path(tmp) / "response.json"
        request.write_text(json.dumps({"question": question, "rows": rows, "need": _need(),
                                       "priority": priority, "max_tokens": max_tokens}),
                           encoding="utf-8")
        entry = ("import sys; sys.path.insert(0, sys.argv[1]); "
                 "from picture_gate import _read_worker; _read_worker(*sys.argv[2:])")
        cmd = [str(ml_python()), "-I", "-B", "-c", entry, str(Path(__file__).resolve().parent),
               str(request), str(response)]
        # The worker owns the ticket and drops its CUDA context on exit, even in a repeated gate loop.
        worker_run.run(cmd, os.environ, "local vision")
        return json.loads(response.read_text(encoding="utf-8"))


def _read_worker(request, response):
    from gpu_cards import bind

    bind()
    from PIL import Image
    from broker_runner import gpu
    from capabilities.lookreview.run import local_answers, make_room
    from paths import runtime_path

    data = json.loads(Path(request).read_text(encoding="utf-8"))

    def pictures(files):
        images = []
        for file in files:
            with Image.open(file) as image:
                images.append(image.copy())
        return images

    rows = data["rows"]
    prepared = [(data["question"], pictures(files)) for files, _ in rows]
    need = data["need"]
    job = {"model": MODEL, "transient": True, "any_server": True, "resources": {"vram_mib": need, "estimated": True}}
    with gpu(job, data["priority"], None, warm_weights=(runtime_path("models/" + MODEL),)):
        make_room(need)
        answers = list(local_answers(prepared, "cuda", max_tokens=data.get("max_tokens", LOCAL_TOKENS),
                                     sampling={**SAMPLING, "seeds": [seed for _, seed in rows]}))
    Path(response).write_text(json.dumps(answers), encoding="utf-8")


def _version():
    import reviewlog

    return reviewlog.text_hash(repr((MODE, SAMPLING, SEED, LOCAL_TOKENS, CAP)))


def _answer(text, *, subject=False):
    flaws = parse_flaws(text, subject=subject)
    return {"ok": flaws is not None, "accept": flaws == [], "flaws": flaws, "text": text}


def _first_looks(paths, priority=PRIORITY):
    """Ask the local model about all new pictures in one load, so that `check` finds the first look in the log."""
    import reviewlog
    from capabilities.lookreview.run import read_image

    log, version = reviewlog.ReviewLog(), f"{_version()}:0"
    new = [p for p in dict.fromkeys(map(str, paths)) if log.lookup(reviewlog.request_key(reviewlog.pixel_hash(p), PROMPT, (), version, MODEL)) is None]
    if len(new) > 1:
        texts = _read([([vision_detail.fit(read_image(p), CAP)], SEED) for p in new], priority)
        for path, text in zip(new, texts):
            reviewlog.cached_call(log, image=reviewlog.pixel_hash(path), question=PROMPT, model=MODEL, prompt_version=version, call=lambda: _answer(text))


def _answers(path, ep, looks, priority=PRIORITY, *, subject=""):
    """Yield (flaws or None, cached, model) per look."""
    import reviewlog
    import vlm_client

    question = question_for(subject)
    if ep["type"] != "local":
        with vlm_client.use_role("gate", endpoint=ep):
            for n in range(looks):
                r = vlm_client.ask_result(question, [path], thinking=True,
                                          parse=lambda text: parse_flaws(text, subject=bool(subject)), seed=n,
                                          temperature=ep.get("temperature") or ENDPOINT_TEMPERATURE)
                _require_answer(r, ep)
                yield r.get("parsed") if r["ok"] else None, bool(r.get("cached")), ep.get("model")
        return
    from capabilities.lookreview.run import read_image

    version = _version()
    for n in range(looks):
        def call():
            return _answer(_local([vision_detail.fit(read_image(path), CAP)], [SEED + n], priority, question=question)[0],
                           subject=bool(subject))

        answer, _ = reviewlog.cached_call(reviewlog.ReviewLog(), image=reviewlog.pixel_hash(path), question=question, model=MODEL,
                                          prompt_version=f"{version}:{n}", call=call)
        yield answer["flaws"] if answer["ok"] else None, bool(answer.get("cached")), MODEL


def check(path, *, looks=None, ep=None, answers=_answers, priority=PRIORITY, rule=None, subject=""):
    """One answer. `accept` is false when any look has a remark that the rule counts, and when the answer is unreadable.
    `flaws` holds every remark, also those the rule ignores."""
    import art_config

    start = time.monotonic()
    ep, cfg = ep or ready(), art_config.load()
    looks, rule = looks or cfg.get("gate_looks"), rule or rule_for(cfg)
    done, flaws, against, ok, cached, model = 0, [], [], True, True, None
    options = {"subject": subject} if subject else {}
    for found, hit, model in answers(path, ep, looks, priority, **options):
        done += 1
        cached = cached and hit
        ok = found is not None
        flaws += found or []
        against = [f for f in found or [] if f["type"] == "subject" or rule != "text_hands" or text_or_hands(f)]
        if against or not ok:
            break
    accept = ok and not against
    said = "; ".join(f"{f['type']}: {f['note']}" if f["note"] else f["type"] for f in against or flaws)
    reason = ("the vision model gave no readable answer" if not ok else said if against else
              f"no remark about lettering or hands; ignored: {said}" if flaws else "no flaw reported")
    return {"ok": ok, "accept": accept, "reason": reason, "flaws": flaws, "rule": rule, "looks": done, "model": model,
            "cached": cached, "seconds": round(time.monotonic() - start, 3), "subject_checked": bool(subject) and ok}


def _pending_picture(path, root, home):
    from after_run import reviewable
    from runs import Run

    row = {"image": path, "ok": False, "accept": False, "review_state": "required"}
    picture = Path(path).resolve()
    for output in (home / "output/artpipe", root / "output/artpipe"):
        if picture.is_relative_to(output):
            parts = picture.relative_to(output).parts
            if len(parts) >= 3 and (output / parts[0] / "manifest.json").is_file():
                run, step = parts[:2]
                try:
                    record = Run(root, run, home)
                    if record.folder == output / run and step in record.done and reviewable(record, step):
                        row["next"] = shlex.join(["./art", "next", f"{run}/{step}"])
                except (OSError, ValueError, KeyError, TypeError):
                    pass  # An unavailable checkpoint still leaves the picture openable.
            break
    return row


def _self_review(paths, rows, refusal):
    from paths import code_root, resolve_runtime_home

    home = resolve_runtime_home()
    pending = [_pending_picture(path, code_root, home) for path in paths]
    reply = {"ok": False, "code": MODEL_IN_USE, "error": str(refusal), "action": "review_picture",
             "review_state": "required", "open": [str(Path(path).absolute()) for path in paths]}
    if refusal.profile:
        reply["model_in_service"] = refusal.profile
    if command := next((row["next"] for row in pending if "next" in row), None):
        reply["next"] = command
    if not rows and len(pending) == 1:
        return {**pending[0], **reply}
    return {**reply, "accepted": [row["image"] for row in rows if row["accept"]], "results": rows + pending}


def inspect(paths):
    """The `./art inspect IMAGE --vision-mode gate` report: one hint per picture."""
    ep = ready()
    paths = list(map(str, paths))
    if ep["type"] == "local":
        _first_looks(paths)
    rows = []
    for index, path in enumerate(paths):
        try:
            rows.append({"image": path, **check(path, ep=ep)})
        except ModelInUse as refusal:
            return _self_review(paths[index:], rows, refusal)
    if len(rows) == 1:
        return {**rows[0], "hint": HINT}
    return {"ok": all(row["ok"] for row in rows), "accepted": [row["image"] for row in rows if row["accept"]],
            "results": rows, "hint": HINT}


def review(path):
    """The short question in the form of `visual_review.review_image`."""
    got = check(path)
    return {"ok": got["ok"], "pass": got["accept"], "mode": MODE, "findings": got["flaws"],
            **({} if got["accept"] else {"why": got["reason"]}), **{key: got[key] for key in ("rule", "looks", "model", "cached", "seconds")}}


def reseed(graph, offset):
    """The same graph with every sampler seed moved by `offset`."""
    graph = copy.deepcopy(graph)
    for node in graph.values():
        for key in ("seed", "noise_seed"):
            if type(node["inputs"].get(key)) is int:
                node["inputs"][key] = (node["inputs"][key] + offset) % 2**64
    return graph


def without_tries(step):
    """Steps that generate a picture had `tries`: more pictures until this model accepted one. `tries: 1` asked for one picture and still does."""
    from model_profiles import DRAW

    if step.get("kind") not in DRAW or "tries" not in step:
        return
    if type(step["tries"]) is not int or step["tries"] != 1:
        raise ValueError(f"{step.get('id', step['kind'])}: tries let a vision model choose the picture, and in our test it chose no better than "
                         "taking the first seed. Generate several drafts with \"variants\": 4 in a brief or batch_size in a step, and choose yourself")
    del step["tries"]
