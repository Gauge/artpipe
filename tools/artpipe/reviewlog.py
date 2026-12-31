"""Review log and cache: every image review in one place (`./art reviews`).

Each record holds the reviewed image's pixel hash, the question and prompt version, the reference
images' pixel hashes, the model, the measured check values at that time, and the verdict and score.
An identical request (same pixels, question, references, prompt version and model) is answered from
the log and marked cached, so an image is never reviewed twice with the same question.

The log is one JSON Lines file under the runtime home (`data/artpipe/reviews/log.jsonl`, or
ARTPIPE_REVIEW_LOG). Lines are appended under a file lock. Imported labels (earlier blind reviews,
calibration runs) use the same schema, so `trust` and `replay` count them from day one.

Top-level imports stay stdlib-only so CLI parsing needs no site-packages.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import threading

SCHEMA = "artpipe.review/1"
LOG = "data/artpipe/reviews/log.jsonl"
VERDICTS = ("accept", "reject")
ACCEPTANCE = Path(__file__).resolve().parents[2] / "workflows/artpipe/refset/acceptance.json"
_THREAD = threading.Lock()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pixel_hash(image) -> str:
    """sha256 of decoded pixels (RGBA, size): a re-encoded copy of the same pixels has the same hash.

    Takes a path, PIL image, raw bytes, or an OpenAI image part / data URL (hashed as given)."""
    if isinstance(image, dict):
        image = (image.get("image_url") or {}).get("url") or json.dumps(image, sort_keys=True)
    if isinstance(image, str) and image.startswith("data:"):
        import base64
        import io
        image = base64.b64decode(image.split(",", 1)[1])
        from PIL import Image
        image = Image.open(io.BytesIO(image))
    elif isinstance(image, (bytes, bytearray)):
        import io
        from PIL import Image
        image = Image.open(io.BytesIO(image))
    elif not hasattr(image, "tobytes"):
        from PIL import Image
        with Image.open(image) as im:
            im.load()
            image = im.copy()
    rgba = image.convert("RGBA")
    h = hashlib.sha256(f"{rgba.size[0]}x{rgba.size[1]}:".encode())
    h.update(rgba.tobytes())
    return h.hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def request_key(image: str, question: str, refs=(), prompt_version: str = "", model: str = "") -> str:
    """The cache key: pixel hash, question, reference pixel hashes (order kept), prompt version, model."""
    doc = {"image": image, "question": question, "refs": list(refs), "prompt": prompt_version, "model": model}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def log_path(path=None) -> Path:
    """The log file: an explicit path, ARTPIPE_REVIEW_LOG, or data/artpipe/reviews/log.jsonl under the home.
    Any other path must stay under the project."""
    from paths import contained, resolve_runtime_home
    home = resolve_runtime_home()
    if path is None:
        path = os.environ.get("ARTPIPE_REVIEW_LOG")
    if path is None:
        return contained(home, LOG)
    out = Path(path).expanduser().resolve()
    if not any(out.is_relative_to(base) for base in (home, Path(__file__).resolve().parents[2])):
        raise ValueError(f"The review log must be under the project: {path}")
    return out


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _THREAD, open(path.with_name(path.name + ".lock"), "a+b") as fh:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def verdict_of(answer) -> tuple[str | None, float | None]:
    """(verdict, score) from a reviewer answer: accept bool, verdict pass/fail/accept/reject, or score."""
    if not isinstance(answer, dict):
        return None, None
    score = answer.get("score")
    score = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
    if isinstance(answer.get("accept"), bool):
        return ("accept" if answer["accept"] else "reject"), score
    word = str(answer.get("verdict") or "").strip().lower()
    if word in ("pass", "accept", "accepted", "yes", "ok"):
        return "accept", score
    if word in ("fail", "reject", "rejected", "no"):
        return "reject", score
    return None, score


class ReviewLog:
    """Append-only review log with a key index (re-read when the file changes)."""

    def __init__(self, path=None):
        self.path = log_path(path)
        self._stamp = None
        self._index: dict[str, dict] = {}
        self._rows: list[dict] = []

    def _load(self):
        try:
            st = self.path.stat()
        except FileNotFoundError:
            self._stamp, self._index, self._rows = None, {}, []
            return
        stamp = (st.st_size, st.st_mtime_ns)
        if stamp == self._stamp:
            return
        rows, index = [], {}
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a torn last line never blocks the log
                rows.append(row)
                if row.get("event") == "review" and row.get("key") and row.get("ok", True) and not row.get("control"):
                    index[row["key"]] = row
        self._stamp, self._rows, self._index = stamp, rows, index

    def rows(self) -> list[dict]:
        self._load()
        return list(self._rows)

    def reviews(self) -> list[dict]:
        return [r for r in self.rows() if r.get("event") == "review"]

    def lookup(self, key: str) -> dict | None:
        self._load()
        return self._index.get(key)

    def append(self, row: dict) -> dict:
        row = {"schema": SCHEMA, "at": now(), **row}
        line = json.dumps(row, ensure_ascii=False, default=_plain) + "\n"
        with _locked(self.path):
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)
        return row

    def record(self, *, image: str, question: str, model: str, verdict=None, score=None, refs=(),
               prompt_version: str = "", checks=None, reviewer: str | None = None, key: str | None = None,
               **extra) -> dict:
        """Store one review. `image` and `refs` are pixel hashes. Returns the stored row."""
        if verdict not in (None, *VERDICTS):
            raise ValueError(f"verdict must be one of {VERDICTS} or None, not {verdict!r}")
        key = key or request_key(image, question, refs, prompt_version, model)
        return self.append({"event": "review", "key": key, "image": image, "question": question,
                            "prompt_version": prompt_version, "refs": list(refs), "model": model,
                            "reviewer": reviewer or model, "checks": checks, "verdict": verdict,
                            "score": score, **extra})

    def served(self, row: dict, **extra) -> dict:
        """A copy of a stored review marked cached; the log notes that a review was saved."""
        self.append({"event": "cached", "key": row["key"], "image": row.get("image"), **extra})
        return {**row, "cached": True}


def cached_call(log: ReviewLog | None, *, image: str, question: str, model: str, call, refs=(),
                prompt_version: str = "", checks=None, fresh: bool = False, meta=None):
    """Answer from the log when an identical request is stored, else call() and store its answer.

    call() returns a dict holding the answer (accept/verdict/score as `verdict_of` reads them).
    Returns (answer, row): answer carries "cached": True when served from the log."""
    key = request_key(image, question, refs, prompt_version, model)
    if log is not None and not fresh:
        hit = log.lookup(key)
        if hit is not None and isinstance(hit.get("answer"), dict):
            row = log.served(hit, **(meta or {}))
            return {**hit["answer"], "cached": True}, row
    if log is None:
        return call(), None
    try:
        answer = call()
    except Exception as exc:   # a failed request is still a review spent: log it, never serve it
        log.record(image=image, question=question, model=model, refs=refs, prompt_version=prompt_version,
                   checks=checks, key=key, ok=False, error=f"{type(exc).__name__}: {exc}"[:500], source="live",
                   **(meta or {}))
        raise
    verdict, score = verdict_of(answer)
    ok = bool(answer.get("ok", True)) if isinstance(answer, dict) else answer is not None
    row = log.record(image=image, question=question, model=model, verdict=verdict, score=score, refs=refs,
                     prompt_version=prompt_version, checks=checks, key=key, ok=ok, answer=answer,
                     source="live", **(meta or {}))
    return answer, row


# ---------------------------------------------------------------- import

def import_records(log: ReviewLog, items, source: str) -> dict:
    """Store labelled reviews from elsewhere. Each item: image (path or pixel hash), question, model,
    verdict (accept/reject) or accept, optional score, refs (paths or hashes), prompt_version, checks,
    reviewer, group, path, control, answer. Items already imported (same source and key) are skipped."""
    seen = {(r.get("source"), r.get("key"), r.get("reviewer_id")) for r in log.reviews()}
    added = skipped = 0
    hashes: dict[str, str] = {}

    def h(value):
        if isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value):
            return value
        value = str(value)
        if value not in hashes:
            hashes[value] = pixel_hash(value)
        return hashes[value]

    for item in items:
        verdict = item.get("verdict")
        if verdict is None and isinstance(item.get("accept"), bool):
            verdict = "accept" if item["accept"] else "reject"
        image = h(item["image"])
        refs = [h(r) for r in item.get("refs") or ()]
        key = request_key(image, item["question"], refs, item.get("prompt_version", ""), item["model"])
        mark = (source, item.get("key") or key, item.get("reviewer_id"))
        if mark in seen:
            skipped += 1
            continue
        seen.add(mark)
        extra = {k: v for k, v in item.items() if k not in (
            "image", "refs", "question", "model", "verdict", "accept", "score", "prompt_version", "checks", "key")}
        if "path" not in extra and not str(item["image"]).isalnum():
            extra["path"] = str(item["image"])
        log.record(image=image, question=item["question"], model=item["model"], verdict=verdict,
                   score=item.get("score"), refs=refs, prompt_version=item.get("prompt_version", ""),
                   checks=item.get("checks"), key=item.get("key") or key, source=source, **extra)
        added += 1
    return {"added": added, "skipped": skipped}


# ---------------------------------------------------------------- trust

def acceptance_review(path=None) -> dict:
    """The `review` block of acceptance.json (limits for trust, ranking and escalation)."""
    doc = json.loads(Path(path or ACCEPTANCE).read_text(encoding="utf-8"))
    return doc.get("review") or {}


def wilson_low(k: int, n: int, z: float = 1.96) -> float:
    """Lower bound of the Wilson score interval for k successes in n trials (0 when n is 0)."""
    if n <= 0:
        return 0.0
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - spread) / den)


def flat_checks(checks: dict | None) -> dict[str, dict]:
    """{name: {ok, value, limit, advisory}} from gate-style checks; nested {pass: ...} sections too."""
    out = {}
    for name, c in (checks or {}).items():
        if isinstance(c, bool):
            out[name] = {"ok": c}
        elif isinstance(c, dict):
            ok = c.get("ok", c.get("pass"))
            if c.get("advisory"):
                ok = None if c.get("would_fail") is None else not c["would_fail"]
            if isinstance(ok, bool):
                out[name] = {**c, "ok": ok}
    return out


def units(reviews, *, reviewer=None, group=None, per_image=False):
    """One unit per (image, question, model), or per image pooling every reviewer: majority verdict,
    mean score, checks.

    A split vote is decided by the mean score against the records' pass_score (else it rejects)."""
    acc: dict[tuple, dict] = {}
    for r in reviews:
        if r.get("control") or r.get("verdict") not in VERDICTS or not r.get("ok", True):
            continue
        if reviewer and reviewer not in (r.get("reviewer"), r.get("model")):
            continue
        if group and not str(r.get("group") or "").startswith(group):
            continue
        u = acc.setdefault(r["image"] if per_image else (r["image"], r.get("question"), r.get("model")), {
            "image": r["image"], "question": r.get("question"), "model": r.get("model"),
            "group": r.get("group"), "path": r.get("path"), "votes": [], "scores": [], "pass": [], "checks": None})
        u["votes"].append(r["verdict"] == "accept")
        if isinstance(r.get("score"), (int, float)):
            u["scores"].append(float(r["score"]))
        if isinstance(r.get("pass_score"), (int, float)):
            u["pass"].append(float(r["pass_score"]))
        if r.get("checks"):
            u["checks"] = r["checks"]
    out = []
    for u in acc.values():
        yes = sum(u["votes"])
        u["score"] = round(sum(u["scores"]) / len(u["scores"]), 3) if u["scores"] else None
        u["accept"] = yes > len(u["votes"]) - yes
        if 2 * yes == len(u["votes"]) and u["score"] is not None and u["pass"]:
            u["accept"] = u["score"] >= sum(u["pass"]) / len(u["pass"])   # a split vote: the mean score decides
        u["reviews"] = len(u["votes"])
        out.append(u)
    return out


def trust(reviews, cfg: dict | None = None, *, reviewer=None, group=None, worst: int = 3, per_image=True) -> dict:
    """Per measured check: how often its pass or fail agrees with reviewer verdicts.

    A check decides a fail alone when the lower 95% bound of the reject share on its fails reaches
    `min_agreement` over at least `min_samples` fails from at least `min_groups` groups; the same for
    passes. Elsewhere a review adds information. Limits come from acceptance.json `review.trust`.
    Each image counts once (every reviewer's votes pooled) unless per_image is False."""
    cfg = {"min_samples": 20, "min_groups": 3, "min_agreement": 0.9, **((cfg or {}).get("trust") or cfg or {})}
    rows = [u for u in units(reviews, reviewer=reviewer, group=group, per_image=per_image) if u["checks"]]
    stats: dict[str, dict] = {}
    for u in rows:
        flat = flat_checks(u["checks"])
        gating = [c["ok"] for c in flat.values() if not c.get("advisory")]
        if gating:
            flat["(all gating checks)"] = {"ok": all(gating)}
        for name, c in flat.items():
            s = stats.setdefault(name, {"n": 0, "pass_accept": 0, "pass_reject": 0, "fail_accept": 0,
                                        "fail_reject": 0, "groups_fail": set(), "groups_pass": set(),
                                        "false_fails": [], "missed": [], "advisory": bool(c.get("advisory"))})
            s["n"] += 1
            side = "pass" if c["ok"] else "fail"
            s[f"{side}_{'accept' if u['accept'] else 'reject'}"] += 1
            s[f"groups_{side}"].add(u.get("group") or "?")
            case = {"image": u["image"][:12], "path": u.get("path"), "group": u.get("group"), "score": u["score"],
                    "reviews": u["reviews"], "value": c.get("value"), "limit": c.get("limit")}
            if not c["ok"] and u["accept"]:
                s["false_fails"].append(case)
            elif c["ok"] and not u["accept"]:
                s["missed"].append(case)
    report = {}
    for name, s in sorted(stats.items()):
        nf = s["fail_accept"] + s["fail_reject"]
        np_ = s["pass_accept"] + s["pass_reject"]
        lo_fail = wilson_low(s["fail_reject"], nf)
        lo_pass = wilson_low(s["pass_accept"], np_)
        decides = []
        if nf >= cfg["min_samples"] and len(s["groups_fail"]) >= cfg["min_groups"] and lo_fail >= cfg["min_agreement"]:
            decides.append("fail")
        if np_ >= cfg["min_samples"] and len(s["groups_pass"]) >= cfg["min_groups"] and lo_pass >= cfg["min_agreement"]:
            decides.append("pass")
        report[name] = {
            "n": s["n"], "advisory": s["advisory"],
            "agreement": round((s["pass_accept"] + s["fail_reject"]) / s["n"], 3) if s["n"] else None,
            "fails": nf, "fail_rejected": s["fail_reject"], "fail_reject_low": round(lo_fail, 3),
            "groups_fail": len(s["groups_fail"]),
            "passes": np_, "pass_accepted": s["pass_accept"], "pass_accept_low": round(lo_pass, 3),
            "groups_pass": len(s["groups_pass"]),
            "decides_alone": decides,
            "review_adds": s["pass_reject"] > 0 or s["fail_accept"] > 0,
            "worst_false_fails": sorted(s["false_fails"], key=lambda c: -(c["score"] or 0))[:worst],
            "worst_missed": sorted(s["missed"], key=lambda c: c["score"] if c["score"] is not None else 99)[:worst],
        }
    return {"ok": True, "units": len(rows), "per_image": per_image, "limits": cfg, "checks": report}


def trust_markdown(doc: dict) -> str:
    lines = [f"{doc['units']} reviewed images with measured checks. Limits: {json.dumps(doc['limits'])}.", "",
             "| check | n | agreement | fails rejected (low) | groups | passes accepted (low) | groups | decides alone |",
             "|---|---:|---:|---|---:|---|---:|---|"]
    for name, s in doc["checks"].items():
        lines.append(f"| {name}{' (advisory)' if s['advisory'] else ''} | {s['n']} | {s['agreement']} | "
                     f"{s['fail_rejected']}/{s['fails']} ({s['fail_reject_low']}) | {s['groups_fail']} | "
                     f"{s['pass_accepted']}/{s['passes']} ({s['pass_accept_low']}) | {s['groups_pass']} | "
                     f"{', '.join(s['decides_alone']) or 'no'} |")
    return "\n".join(lines)


def stats(log: ReviewLog) -> dict:
    rows = log.rows()
    reviews = [r for r in rows if r.get("event") == "review"]
    by_source: dict[str, int] = {}
    for r in reviews:
        by_source[r.get("source") or "?"] = by_source.get(r.get("source") or "?", 0) + 1
    return {"ok": True, "log": str(log.path), "reviews": len(reviews), "cached": sum(r.get("event") == "cached" for r in rows),
            "live": sum(r.get("source") == "live" for r in reviews), "controls": sum(bool(r.get("control")) for r in reviews),
            "images": len({r["image"] for r in reviews}), "by_source": by_source}


def _plain(o):
    return o.item() if hasattr(o, "item") else str(o)


# ---------------------------------------------------------------- CLI

def add_parser(sub) -> None:
    cmd = sub.add_parser("reviews", help="review log and cache, check trust, ranked review and replay")
    acts = cmd.add_subparsers(dest="reviews_action", required=True)
    p = acts.add_parser("stats", help="counts in the review log")
    p.add_argument("--log")
    p = acts.add_parser("show", help="stored reviews of one image (path or pixel hash)")
    p.add_argument("image")
    p.add_argument("--log")
    p = acts.add_parser("import", help="store labelled reviews from a JSON list or JSON Lines file")
    p.add_argument("file")
    p.add_argument("--source", required=True, help="name of the origin (kept with each record)")
    p.add_argument("--log")
    p = acts.add_parser("trust", help="agreement of each measured check with reviewer verdicts")
    p.add_argument("--reviewer", help="only this reviewer or model")
    p.add_argument("--group", help="only groups starting with this text")
    p.add_argument("--limits", help="acceptance.json holding the review block")
    p.add_argument("--md", action="store_true", help="print a Markdown table")
    p.add_argument("--log")
    p = acts.add_parser("pick", help="rank gate passes by measured checks and review the best first")
    p.add_argument("candidates", help="refset gate.json, brief check.json, or a JSON candidate list")
    p.add_argument("--slot", action="append", default=[], help="only this gate view (repeat)")
    p.add_argument("--front", help="approved front shown beside each candidate")
    p.add_argument("--yaw", type=int)
    p.add_argument("--pose")
    p.add_argument("--notes")
    p.add_argument("--step", choices=("final", "chain"), default="final",
                   help="final pick of a stage (reviewed) or an earlier chain step (reviewed only on escalation)")
    p.add_argument("--review-at", choices=("final", "every"), help="override acceptance.json review_at")
    p.add_argument("--limit", type=int, help="most reviews per slot (default from acceptance.json)")
    p.add_argument("--second", action="store_true", help="confirm the accepted final pick with a second pass")
    p.add_argument("--control", help="known-bad image reviewed once per run (fresh) before the picks")
    p.add_argument("--run", help="run id the control belongs to")
    p.add_argument("--dry", action="store_true", help="rank and report what would be reviewed; no requests")
    p.add_argument("--limits")
    p.add_argument("--log")
    p = acts.add_parser("replay", help="replay past stage decisions from the log under a review policy")
    p.add_argument("slots", help="JSON: [{slot, run, candidates: [{image, gate_ok, checks?}], actual: {pick, reviews}}]")
    p.add_argument("--limits")
    p.add_argument("--review-at", choices=("final", "every"))
    p.add_argument("--rank-by", choices=("margin", "mean", "score"))
    p.add_argument("--second-pass", action="store_true", default=None,
                   help="confirm each accepted final pick with the `second` labels")
    p.add_argument("--log")


def dispatch(args) -> dict:
    log = ReviewLog(args.log)
    act = args.reviews_action
    if act == "stats":
        return stats(log)
    if act == "show":
        image = args.image if len(args.image) == 64 and not Path(args.image).exists() else pixel_hash(args.image)
        return {"ok": True, "image": image, "rows": [r for r in log.rows() if r.get("image") == image]}
    if act == "import":
        text = Path(args.file).read_text(encoding="utf-8-sig")
        items = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
        return {"ok": True, **import_records(log, items, args.source)}
    if act == "trust":
        doc = trust(log.reviews(), acceptance_review(args.limits), reviewer=args.reviewer, group=args.group)
        if args.md:
            print(trust_markdown(doc))
            return {"ok": True}
        return doc
    import reviewrank
    if act == "pick":
        return reviewrank.pick_cli(args, log)
    if act == "replay":
        return reviewrank.replay_cli(args, log)
    raise ValueError(act)
