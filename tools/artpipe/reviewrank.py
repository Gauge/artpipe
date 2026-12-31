"""Review in rank order: measure first, then review only the best gate passes.

One helper for every flow that picks among candidates (refset views, pose chains, rotation steps,
brief checks). Candidates that fail the gate are never reviewed. Passes are ranked by their measured
checks (distance from each limit), the best is reviewed first, and review stops at the first accept or
after `max_reviews` (acceptance.json `review`). In a chain, `review_at: final` (default) reviews only
a stage's final pick; earlier steps take the best-ranked pass unreviewed unless its checks escalate
(a check within `near_limit` of its limit, or an advisory check that would fail while the gate passes).
`every` reviews every step. One known-bad control per run, always fresh, checks the reviewer.

    import reviewrank
    out = reviewrank.review_ranked(cands, review, final=True)   # review(cand) -> {"accept": bool, ...}
    reviewrank.control_once(log, run_id, review_control)        # once per run, fresh

Candidates: {"id", "image" (path), "checks": {name: {ok, value, limit, advisory?, would_fail?}},
"gate_ok"? (default: every non-advisory check ok), "score"? (used by rank_by "score")}.
"""

from __future__ import annotations

import json
from pathlib import Path

import reviewlog

DEFAULTS = {"max_reviews": 3, "review_at": "final", "second_pass": False, "near_limit": 0.1,
            "rank_by": "margin", "control": "run"}
# Keys read from a dict value when the limit is one number (first match wins; "change" is compared by size).
VALUE_KEYS = ("value", "change", "error", "lean", "drift", "distance", "min", "max", "share")


def policy(cfg: dict | None = None, **override) -> dict:
    """Review policy: DEFAULTS < acceptance.json review block < explicit overrides (None ignored)."""
    out = {**DEFAULTS, **{k: v for k, v in (cfg or {}).items() if k in DEFAULTS}}
    out.update({k: v for k, v in override.items() if v is not None})
    if out["review_at"] not in ("final", "every"):
        raise ValueError("review_at is final or every")
    if out["rank_by"] not in ("margin", "mean", "score"):
        raise ValueError("rank_by is margin, mean or score")
    if int(out["max_reviews"]) < 1:
        raise ValueError("max_reviews must be at least 1")
    return out


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _scalar(value):
    if _num(value):
        return float(value)
    if isinstance(value, dict):
        for k in VALUE_KEYS:
            if _num(value.get(k)):
                return abs(float(value[k])) if k == "change" else float(value[k])
    return None


def _one_sided(v: float, limit: float, ok: bool, op=None) -> float | None:
    """Signed distance from a one-number limit as a share of the room on that side (positive = inside)."""
    if v == limit:
        return None if float(v).is_integer() else 0.0   # integer equality is an exact-match rule
    if op in ("<=", "<", "max"):
        upper = True
    elif op in (">=", ">", "min"):
        upper = False
    else:
        upper = (v < limit) == ok    # infer the side from the outcome
    share = 0.0 <= v <= 1.0 and 0.0 < limit < 1.0
    room = (limit if upper else 1.0 - limit) if share else (abs(limit) or 1.0)
    return ((limit - v) if upper else (v - limit)) / room


def check_margin(c: dict) -> float | None:
    """Distance of one check's value from its limit, -1..1 (negative fails; None when not measurable)."""
    if not isinstance(c, dict) or c.get("advisory") or not isinstance(c.get("ok"), bool):
        return None
    value, limit, ok = c.get("value"), c.get("limit"), c["ok"]
    m = None
    if isinstance(limit, (list, tuple)) and len(limit) == 2 and all(_num(x) for x in limit):
        v = _scalar(value)
        lo, hi = sorted(float(x) for x in limit)
        if v is not None and hi > lo:
            m = min(v - lo, hi - v) / (hi - lo) * 2
    elif isinstance(limit, dict) and isinstance(value, dict):
        parts = [check_margin({"ok": ok, "value": value[k], "limit": limit[k], "op": c.get("op")})
                 for k in limit if k in value]
        parts = [p for p in parts if p is not None]
        m = min(parts) if parts else None
    elif _num(limit):
        if isinstance(value, dict) and _scalar(value) is None:
            # Several answers against one limit (e.g. yes-probabilities): the side comes from a passing
            # check where every answer lies on one side; a fail without `op` is not measurable.
            nums = [float(x) for x in value.values() if _num(x)]
            op = c.get("op")
            if nums and (op in (">=", ">", "min") or (op is None and ok and min(nums) >= limit)):
                m = _one_sided(min(nums), float(limit), ok, ">=")
            elif nums and (op in ("<=", "<", "max") or (op is None and ok and max(nums) <= limit)):
                m = _one_sided(max(nums), float(limit), ok, "<=")
        else:
            v = _scalar(value)
            if v is not None:
                m = _one_sided(v, float(limit), ok, c.get("op"))
    if m is None:
        return None
    return max(-1.0, min(1.0, m))


def margins(checks: dict | None) -> dict[str, float]:
    return {k: m for k, c in reviewlog.flat_checks(checks).items() if (m := check_margin(c)) is not None}


def gate_ok(cand: dict) -> bool:
    if isinstance(cand.get("gate_ok"), bool):
        return cand["gate_ok"]
    flat = reviewlog.flat_checks(cand.get("checks"))
    return bool(flat) and all(c["ok"] for c in flat.values() if not c.get("advisory"))


def rank_key(cand: dict, rank_by: str = "margin") -> tuple:
    """Higher sorts first: weakest-check margin then mean margin (margin), mean only, or the given score."""
    ms = list(margins(cand.get("checks")).values())
    low = min(ms) if ms else 0.0
    mean = sum(ms) / len(ms) if ms else 0.0
    if rank_by == "score" and _num(cand.get("score")):
        return (float(cand["score"]), low, mean)
    if rank_by == "mean":
        return (mean, low)
    return (low, mean)


def rank(cands, rank_by: str = "margin") -> list[dict]:
    """Gate passes only, best first (stable for ties)."""
    return sorted((c for c in cands if gate_ok(c)), key=lambda c: rank_key(c, rank_by), reverse=True)


def escalation(cand: dict, near_limit: float) -> list[str]:
    """Why an unreviewed chain step still needs a review: a check near its limit, or checks that disagree."""
    why = [f"{k} within {near_limit} of its limit ({m:.3f})" for k, m in margins(cand.get("checks")).items()
           if 0 <= m < near_limit]
    for k, c in (cand.get("checks") or {}).items():
        if isinstance(c, dict) and c.get("advisory") and c.get("would_fail"):
            why.append(f"advisory {k} would fail while the gate passes")
    return why


def review_ranked(cands, review, *, final: bool = True, cfg: dict | None = None, second=None, **override) -> dict:
    """Rank gate passes and review the best first; stop at the first accept or after max_reviews.

    review(cand) -> answer dict ({"accept": bool, "score"?, "cached"?}); second(cand), when given and
    the policy asks for a second pass, confirms an accepted final pick. Returns the pick (or None), every
    review made in order, and counts (reviews, cached, gate fails skipped)."""
    pol = policy(cfg, **override)
    cands = list(cands)
    ranked = rank(cands, pol["rank_by"])
    out = {"pick": None, "status": "no gate pass", "final": final, "policy": pol, "reviews": [],
           "ranked": [c.get("id", c.get("image")) for c in ranked], "gate_fails": len(cands) - len(ranked)}
    if not ranked:
        return out
    if not final and pol["review_at"] == "final":
        why = escalation(ranked[0], pol["near_limit"])
        if not why:
            out.update(pick=ranked[0], status="best measured (chain step, not reviewed)")
            return out
        out["escalated"] = why
    out["status"] = "no accept within the limit"
    for cand in ranked[:int(pol["max_reviews"])]:
        ans = review(cand)
        accepted = reviewlog.verdict_of(ans)[0] == "accept"
        out["reviews"].append(_review_facts(cand, ans))
        if accepted and final and pol["second_pass"] and second is not None:
            ans2 = second(cand)
            ok2 = reviewlog.verdict_of(ans2)[0] == "accept"
            out["reviews"].append({**_review_facts(cand, ans2), "pass": 2})
            accepted = ok2
        if accepted:
            out.update(pick=cand, status="accepted")
            break
    out["review_count"] = sum(not r["cached"] for r in out["reviews"])
    out["cached_count"] = sum(r["cached"] for r in out["reviews"])
    return out


def _review_facts(cand, answer):
    answer = answer or {}
    verdict, score = reviewlog.verdict_of(answer)
    return {"id": cand.get("id", cand.get("image")), "accept": None if verdict is None else verdict == "accept",
            "score": score, "cached": bool(answer.get("cached")),
            **{k: answer[k] for k in ("outcome", "attempts", "error") if k in answer}}


def control_once(log: reviewlog.ReviewLog, run: str, review_control) -> dict:
    """Review the known-bad control once per run (never cached). Later calls in the run reuse its result.

    review_control() -> answer dict; the control is caught when the answer rejects. A missed control
    means the reviewer is not working: stop and report instead of trusting its accepts."""
    for row in reversed(log.reviews()):
        if row.get("control") and row.get("run") == run and row.get("verdict") is not None:
            return {"run": run, "caught": row.get("verdict") == "reject", "reused": True, "score": row.get("score")}
    ans = review_control()
    verdict, score = reviewlog.verdict_of(ans)
    log.append({"event": "review", "control": True, "run": run, "verdict": verdict, "score": score,
                "model": (ans or {}).get("model"), "image": (ans or {}).get("image_hash"), "ok": verdict is not None})
    return {"run": run, "caught": verdict == "reject", "reused": False, "score": score,
            **{k: ans[k] for k in ("outcome", "attempts", "error") if ans and k in ans}}


# ---------------------------------------------------------------- candidate files

def candidates_from(path, slots=()) -> dict[str, list[dict]]:
    """{slot: [candidate]} from a refset gate.json (results per view), a brief check.json, or a list."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    base = Path(path).resolve().parent

    def where(p):
        p = Path(p)
        return str(p if p.is_absolute() or p.exists() else (base / p if (base / p).exists() else p))

    out: dict[str, list[dict]] = {}
    if isinstance(doc, dict) and isinstance(doc.get("results"), dict):          # refset gate
        for view, rows in doc["results"].items():
            out[view] = [{"id": f"{view}#{r.get('candidate', i)}", "image": where(r["file"]), "checks": r.get("checks"),
                          "gate_ok": not {k for k in (r.get("failed") or {}) if k != "vlm"}, "score": r.get("score")}
                         for i, r in enumerate(rows) if r.get("file")]
    elif isinstance(doc, dict) and isinstance(doc.get("results"), list):         # brief check
        out["check"] = [{"id": Path(r["image"]).name, "image": where(r["image"]), "gate_ok": bool(r.get("pass")),
                         "checks": {k: v for k, v in r.items() if isinstance(v, dict) and "pass" in v}}
                        for r in doc["results"]]
    elif isinstance(doc, list):
        for i, c in enumerate(doc):
            out.setdefault(str(c.get("slot", "candidates")), []).append({"id": c.get("id", str(i)), **c})
    else:
        raise ValueError(f"Unrecognised candidate file: {path}")
    return {k: v for k, v in out.items() if not slots or k in slots}


def pick_cli(args, log) -> dict:
    """./art reviews pick: one ranked review per slot with the standard reviewer (or a dry ranking)."""
    pol = policy(reviewlog.acceptance_review(args.limits), review_at=args.review_at, max_reviews=args.limit,
                 second_pass=True if args.second else None)
    slots = candidates_from(args.candidates, args.slot)
    final = args.step == "final"
    if args.dry:
        return {"ok": True, "policy": pol, "slots": {s: {
            "ranked": [{"id": c["id"], "image": c["image"], "low_margin": round(rank_key(c)[0], 3),
                        "escalate": escalation(c, pol["near_limit"])} for c in rank(cs, pol["rank_by"])],
            "gate_fails": [c["id"] for c in cs if not gate_ok(c)]} for s, cs in slots.items()}}
    import vlm_client
    with vlm_client.use_role("judge"):   # the optional reviewer: roles.judge (./art config)
        return _review_slots(args, log, pol, slots, final, vlm_client)


def _review_slots(args, log, pol, slots, final, vlm_client):
    reviewer_cls = vlm_client.load_reviewer_client()
    client = reviewer_cls(log=log)
    view = dict(front=args.front, yaw=args.yaw, pose=args.pose, notes=args.notes)
    result = {"ok": True, "policy": pol, "slots": {}}
    if args.control:
        run = args.run or Path(args.candidates).resolve().parent.name
        ctl = control_once(log, run, lambda: client.review_view(args.control, fresh=True, **view))
        result["control"] = ctl
        if not ctl["caught"]:
            return {**result, "ok": False, "error": ctl.get("error") or "the reviewer did not reject the known-bad control"}
    for slot, cands in slots.items():
        out = review_ranked(cands, lambda c: client.review_view(c["image"], checks=c.get("checks"), **view),
                            final=final, cfg=pol,
                            second=lambda c: client.review_view(c["image"], checks=c.get("checks"), fresh=True, **view))
        pick = out.pop("pick")
        out.pop("policy")
        result["slots"][slot] = {**out, "pick": pick and {"id": pick["id"], "image": pick["image"]}}
    return result


# ---------------------------------------------------------------- replay

def _matches(row: dict, sel) -> bool:
    if isinstance(sel, str):
        return sel in (row.get("model"), row.get("reviewer"))
    return all(row.get(k) == v for k, v in sel.items())


def labels(log: reviewlog.ReviewLog, prefer=()) -> dict[str, dict]:
    """{image hash: unit} from the first selector in `prefer` with a label for that image.

    A selector is a model or reviewer name, or a dict of record fields that must all match
    (e.g. {"model": "MODEL", "variant": "three_full_low"}). No selectors: every reviewer pooled."""
    reviews = log.reviews()
    out: dict[str, dict] = {}
    for sel in (prefer or [None]):
        chosen = [r for r in reviews if sel is None or _matches(r, sel)]
        for u in reviewlog.units(chosen, per_image=True):
            out.setdefault(u["image"], u)
    return out


def _numbers(cand: dict) -> dict:
    """The measured numbers shown for a pick: weakest-check margin and each check's value and outcome."""
    flat = reviewlog.flat_checks(cand.get("checks"))
    ms = margins(cand.get("checks"))
    return {"gate_ok": gate_ok(cand), "low_margin": round(min(ms.values()), 3) if ms else None,
            "weakest": min(ms, key=ms.get) if ms else None,
            "fails": sorted(k for k, c in flat.items() if not c["ok"]),
            "values": {k: c.get("value") for k, c in flat.items()
                       if _num(c.get("value")) or (isinstance(c.get("value"), dict) and _scalar(c["value"]) is not None)}}


def replay(slots, log: reviewlog.ReviewLog, cfg: dict | None = None, prefer=(), truth=(), second=(),
           controls_actual=None, **override) -> dict:
    """Replay stage decisions from stored labels: reviews the policy would need, and changed picks.

    slots: [{slot, run, final?, candidates: [{image (hash), id?, gate_ok?, checks?}], actual: {pick, reviews}}].
    `prefer` selects the labels standing in for the reviewer the policy calls; `truth` the labels that
    judge each pick (default: the same); `second` the labels of a second pass (policy second_pass).
    A candidate the policy reviews but the log has no label for is listed under `unlabelled` and counted
    as rejected (a new review would be needed there). An image already reviewed earlier in the replay
    is served from the cache and costs nothing. A slot with "sequential": true holds successive attempts:
    they are reviewed in the given order (gate passes only, no limit) until the first accept.
    controls_actual: {run: control reviews the old flow spent}."""
    pol = policy(cfg, **override)
    lab = labels(log, prefer)
    true = labels(log, truth) if truth else lab
    lab2 = labels(log, second) if second else lab
    rows, runs, unlabelled, seen = [], set(), [], set()
    for s in slots:
        cands = {c["image"]: c for c in s["candidates"]}

        def answer(c, table, tag):
            if (tag, c["image"]) in seen:
                cached = True
            else:
                seen.add((tag, c["image"]))
                cached = False
            u = table.get(c["image"])
            if u is None:
                if not cached:
                    unlabelled.append({"slot": s["slot"], "image": c["image"], "id": c.get("id"), "pass": tag})
                return {"accept": False, "cached": cached}
            return {"accept": u["accept"], "score": u["score"], "cached": cached}

        review = lambda c: answer(c, lab, 1)
        if s.get("sequential"):
            out = {"pick": None, "status": "no accept", "reviews": [], "ranked": [c for c in s["candidates"] if gate_ok(c)]}
            for c in out["ranked"]:
                one = review_ranked([c], review, final=True, cfg=pol, second=lambda c: answer(c, lab2, 2))
                out["reviews"] += one["reviews"]
                if one["pick"]:
                    out.update(pick=one["pick"], status="accepted")
                    break
        else:
            out = review_ranked(s["candidates"], review, final=s.get("final", True), cfg=pol,
                                second=lambda c: answer(c, lab2, 2))
        pick = out["pick"]["image"] if out["pick"] else None
        actual = (s.get("actual") or {}).get("pick")
        runs.add(s.get("run"))

        def info(h):
            if h is None:
                return None
            c = cands.get(h, {"image": h})
            return {"image": h[:12], "id": c.get("id"), "reviewer": (lab.get(h) or {}).get("accept"),
                    "reviewer_score": (lab.get(h) or {}).get("score"), "truth": (true.get(h) or {}).get("accept"),
                    "truth_score": (true.get(h) or {}).get("score"), **_numbers(c)}

        rows.append({"slot": s["slot"], "run": s.get("run"), "candidates": len(s["candidates"]),
                     "gate_passes": len(out["ranked"]), "reviews": sum(not r["cached"] for r in out["reviews"]),
                     "cached": sum(r["cached"] for r in out["reviews"]),
                     "actual_reviews": (s.get("actual") or {}).get("reviews"), "status": out["status"],
                     "escalated": out.get("escalated"), "pick": info(pick), "actual_pick": info(actual),
                     "changed": pick != actual})
    controls = len(runs) if pol["control"] == "run" else 0
    new = sum(r["reviews"] for r in rows) + controls
    old_controls = sum((controls_actual or {}).values())
    old = sum(r["actual_reviews"] or 0 for r in rows) + old_controls
    good = lambda key: sum(bool(r[key]) and r[key]["truth"] is True for r in rows)
    bad = lambda key: sum(bool(r[key]) and r[key]["truth"] is False for r in rows)
    acc_new, acc_old = sum(r["pick"] is not None for r in rows), sum(r["actual_pick"] is not None for r in rows)
    return {"ok": True, "policy": pol, "slots": rows, "unlabelled": unlabelled,
            "totals": {"slots": len(rows), "runs": len(runs), "reviews_new": new, "controls_new": controls,
                       "cached_new": sum(r["cached"] for r in rows),
                       "reviews_actual": old, "controls_actual": old_controls,
                       "accepted_new": acc_new, "accepted_actual": acc_old,
                       "accepted_good_new": good("pick"), "accepted_bad_new": bad("pick"),
                       "accepted_good_actual": good("actual_pick"), "accepted_bad_actual": bad("actual_pick"),
                       "per_accept_new": round(new / acc_new, 2) if acc_new else None,
                       "per_accept_actual": round(old / acc_old, 2) if acc_old else None,
                       "per_good_accept_new": round(new / good("pick"), 2) if good("pick") else None,
                       "per_good_accept_actual": round(old / good("actual_pick"), 2) if good("actual_pick") else None,
                       "changed_picks": sum(r["changed"] for r in rows)}}


def replay_cli(args, log) -> dict:
    slots = json.loads(Path(args.slots).read_text(encoding="utf-8-sig"))
    doc = slots if isinstance(slots, dict) else {"slots": slots}
    return replay(doc["slots"], log, reviewlog.acceptance_review(args.limits), prefer=doc.get("prefer", ()),
                  truth=doc.get("truth", ()), second=doc.get("second", ()), controls_actual=doc.get("controls_actual"),
                  review_at=args.review_at, rank_by=args.rank_by, second_pass=args.second_pass)
