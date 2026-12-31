"""Review status of earlier outputs that a plan or run consumes (facts only; nothing here blocks or changes a job).

For each source the fact is one compact dict:
  {"review": "pass" | "fail" | "seen" | "measured only" | "no record", ...}
  pass / fail   a recorded review: a bundle review.json asset with reviewed=true (fail when it lists defects),
                or the review log (`./art reviews`) on the same image pixels (fail when any review rejected it).
                Adds by, via, defects (fail only), counts (log reviews).
  seen          a note recorded with `./art saw RUN/STEP "..."` in looks.jsonl. Adds saw, via ("saw") and checks_failed.
  measured only the step recorded checks and nobody reviewed it. Adds checks {passed, failed, skipped}.
  no record     no review and no checks: an imported file, or a step without measurements. Adds why.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import artifacts

IMAGES = {".png", ".webp", ".jpg", ".jpeg", ".avif"}
DEFECT_KEYS = ("defects", "issues", "reasons", "reason", "notes")
BAD = (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError)


def _text(value, limit=200):
    if isinstance(value, (list, tuple)):
        value = "; ".join(str(v) for v in value[:5])
    return str(value).strip()[:limit]


class Sources:
    """Reads reviews once per invocation. Bundles and the review log are read lazily."""

    def __init__(self, bindings):
        self.bindings = bindings
        self._bundles = None
        self._log = None
        self._digests = {}

    # ---- stores

    def bundles(self, run):
        """{(manifest, manifest_sha256, step): asset} from review.json files that can hold this run's reviews."""
        if self._bundles is None:
            found, stamped = {}, []
            for root in {run.store.home, run.root}:
                for path in (root / "output/review").glob("*/review.json"):
                    if not path.parent.name.startswith("."):
                        with contextlib.suppress(OSError):
                            stamped.append((path.stat().st_mtime_ns, path))
            for _, path in sorted(stamped):   # the most recently edited bundle entry wins, as in the catalog
                try:
                    bundle = json.loads(path.read_text(encoding="utf-8"))
                    for asset in bundle["assets"]:
                        key = (asset.get("manifest", bundle["manifest"]),
                               asset.get("manifest_sha256", bundle["manifest_sha256"]), asset["id"])
                        found[key] = {**asset, "reviewer": asset.get("reviewer", bundle.get("reviewer"))}
                except BAD:
                    continue
            self._bundles = found
        return self._bundles

    def log(self):
        """{pixel hash: [review rows]} from the review log, or {} when it has none."""
        if self._log is None:
            self._log = {}
            try:
                import reviewlog
                for row in reviewlog.ReviewLog().reviews():
                    if (row.get("ok", True) and not row.get("control") and row.get("image")
                            and row.get("verdict") in reviewlog.VERDICTS):
                        self._log.setdefault(row["image"], []).append(row)
            except BAD:
                pass
        return self._log

    # ---- one source

    def owner(self, run_id, name):
        run = self.bindings.run(run_id)
        if name in run.carried:
            run = self.bindings.origin(name, run.carried[name])
        return run if name in run.done else None

    def of(self, run, name) -> dict:
        """The review status of finished step `name` in `run`."""
        try:
            return self._of(run, name)
        except BAD as exc:
            return {"review": "unknown", "why": f"{type(exc).__name__}: {exc}"[:120]}

    def _of(self, run, name):
        row = run.done[name]
        fails, passes, defects, by, via = 0, 0, [], [], []
        digest = self._digests.get(run.manifest)
        if digest is None:
            from step_cache import sha
            digest = self._digests[run.manifest] = sha(run.root / run.manifest)
        asset = self.bundles(run).get((run.manifest, digest, name))
        if asset and asset.get("reviewed") is True:
            if str(asset.get("defects") or "").strip():
                fails += 1
                defects.append(_text(asset["defects"]))
            else:
                passes += 1
            by.append(asset.get("reviewer"))
            via.append("bundle")
        counts = None
        primary = run.root / row.get("result", {}).get("path", "")
        if self.log() and primary.suffix.lower() in IMAGES and primary.is_file():
            import reviewlog
            rows = self.log().get(reviewlog.pixel_hash(primary), [])
            if rows:
                counts = {v: sum(r["verdict"] == v for r in rows) for v in reviewlog.VERDICTS}
                rejects = [r for r in rows if r["verdict"] == "reject"]
                last = (rejects or rows)[-1]
                fails += bool(rejects)
                passes += not rejects
                if rejects:
                    answer = last.get("answer") if isinstance(last.get("answer"), dict) else {}
                    found = next((answer[k] for k in DEFECT_KEYS if answer.get(k)), None)
                    if found:
                        defects.append(_text(found))
                by.append(last.get("reviewer"))
                via.append("review log")
        if fails or passes:
            fact = {"review": "fail" if fails else "pass"}
            if defects:
                fact["defects"] = "; ".join(defects)[:300]
            if by := [b for b in dict.fromkeys(by) if b]:
                fact["by"] = by[0] if len(by) == 1 else by
            fact["via"] = via[0] if len(set(via)) == 1 else via
            if counts:
                fact["log"] = counts
            if fails and passes:
                fact["mixed"] = True
            return fact
        import flow
        looks = [entry for entry in flow.read((run.root / run.manifest).parent) if entry.get("step") == name]
        checks = row.get("checks") or []
        skipped = sum(bool(c.get("skipped")) for c in checks)
        failed = sum(not c.get("ok") for c in checks if not c.get("skipped"))
        if looks:
            return {"review": "seen", "saw": _text(looks[-1]["saw"]), "via": "saw",
                    **({"count": len(looks)} if len(looks) > 1 else {}), **({"checks_failed": failed} if failed else {})}
        if checks or (row.get("result") or {}).get("health"):
            return {"review": "measured only",
                    "checks": {"passed": len(checks) - skipped - failed, "failed": failed, "skipped": skipped}}
        return {"review": "no record", "why": "no review and no checks recorded"}

    # ---- references

    def ref(self, value, run=None, carried=None):
        """The fact for one input value: @RUN:STEP[/leaf], a carried @STEP, an output path, or any other file.
        `run` is the consuming run when the value points inside it (a step of the same job)."""
        value = str(value)
        try:
            if pair := artifacts.external(value):
                owner = self.owner(*pair)
                return self.of(owner, pair[1]) if owner else {"review": "no record", "why": "step not completed"}
            if value.startswith("@"):
                name = value[1:].partition("/")[0]
                if carried and name in carried:
                    owner = self.bindings.origin(name, carried[name])
                    return self.of(owner, name)
                if run is not None and name in run.done:
                    return self.of(run, name)
                return {"review": "no record", "why": "produced earlier in this job"}
            return self.path(value, run)
        except BAD as exc:
            return {"review": "unknown", "why": f"{type(exc).__name__}: {exc}"[:120]}

    def path(self, value, run=None):
        """A file path: an output of a recorded run, otherwise an imported file."""
        path = Path(value)
        if path.is_absolute():
            for root in (self.bindings.home, self.bindings.root):
                if path.is_relative_to(root):
                    path = path.relative_to(root)
                    break
        parts = path.parts
        if len(parts) >= 5 and parts[:2] == ("output", "artpipe"):
            try:
                owner = self.bindings.run(parts[2])
                if parts[3] in owner.carried:
                    owner = self.bindings.origin(parts[3], owner.carried[parts[3]])
                if parts[3] in owner.done:
                    return self.of(owner, parts[3])
            except BAD:
                pass
        return {"review": "no record", "why": "not an Artpipe output (imported file)"}


def planned(doc, bindings, paths) -> dict:
    """{input value: fact} for every input of the planned steps that names a file or an earlier output.
    `paths(step)` yields (owner, key) input locations (contract.paths)."""
    sources, found = Sources(bindings), {}
    carried = doc.get("carried") or {}
    for j in doc["steps"]:
        for owner, key in paths(j):
            value = owner[key]
            if not isinstance(value, str) or not value or value.startswith("$") or value in found:
                continue
            if value.startswith("@") and not artifacts.external(value):
                name = value[1:].partition("/")[0]
                if name not in carried:
                    continue   # produced by this job: no earlier output to report
            found[value] = sources.ref(value, carried=carried)
    return found


def consumed(run, bindings=None) -> dict:
    """{step: {input: fact}} for the inputs the finished steps of `run` consumed (live: later reviews show)."""
    import runs
    bindings = bindings or runs.Bindings(run.store.root, run.store.home)
    sources, out = Sources(bindings), {}
    for name, row in run.done.items():
        facts, inputs = {}, row.get("inputs") or {}
        named = tuple(f"output/artpipe/{i['origin']['run']}/{i['origin']['step']}/"
                      for i in inputs.values() if i.get("origin"))
        for value, item in inputs.items():
            origin = item.get("origin")
            if not origin and not value.startswith("@") and str(item.get("path", "")).startswith(named):
                continue   # another file of a step whose reference is already listed
            if origin:
                owner = sources.owner(origin["run"], origin["step"])
                facts[value] = (sources.of(owner, origin["step"]) if owner
                                else {"review": "no record", "why": "step not completed"})
            elif value.startswith("@"):
                facts[value] = sources.ref(value, run=run, carried=run.carried)
            else:
                facts[value] = sources.path(item.get("path") or value, run)
        if facts:
            out[name] = facts
    return out
