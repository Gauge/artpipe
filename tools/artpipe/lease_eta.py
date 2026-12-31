"""Service-time estimates from local completed leases."""

from collections import defaultdict
import json
import math


def _identity(job):
    return (job.get("model") or job.get("step") or job.get("kind"),
            job.get("lane", "main"))


def shape(step, graph):
    fields = ("width", "height", "steps", "batch_size")
    dimensions = {field: step[field] if field in step else sorted({
        node["inputs"][field] for node in graph.values()
        if type(node["inputs"].get(field)) is int
    }) for field in fields}
    return dict(dimensions, **{k: step[k] for k in ("kind", "engine", "variant", "weight_dtype", "offload")
                               if k in step})


def _cohort(job, warm):
    return (*_identity(job), json.dumps(job.get("shape"), sort_keys=True), warm)


class History:
    def __init__(self, leases):
        self.exact = defaultdict(list)
        self.legacy = defaultdict(list)
        for row in leases:
            job = json.loads(row["job"])
            usage = json.loads(row["usage"] or "{}")
            seconds = row["finished"] - row["claimed"]
            if not _identity(job)[0] or seconds <= 0:
                continue
            warm = bool(usage.get("residency", {}).get("reuse")) and job.get("lane") != "sandbox"
            if job.get("shape") is None:
                self.legacy[(*_identity(job), warm)].append(seconds)
            else:
                self.exact[_cohort(job, warm)].append(seconds)

    def interval(self, job, warm, *, elapsed=0):
        samples = sorted(s for s in self.exact.get(_cohort(job, warm), ()) if s > elapsed)
        source = "completed_leases"
        if not samples:
            samples = sorted(s for s in self.legacy.get((*_identity(job), warm), ()) if s > elapsed)
            source = "legacy_model_leases"
        if samples:
            last = len(samples) - 1
            lo = samples[math.floor(last * .1)] - elapsed
            hi = samples[math.ceil(last * .9)] - elapsed
            if len(samples) < 5:
                lo, hi = lo * .8, hi * 1.25
            return lo, hi, len(samples), source
        seconds = job.get("resources", {}).get("seconds")
        if type(seconds) in (int, float) and elapsed < seconds < float("inf"):
            remaining = seconds - elapsed
            return remaining, remaining, 0, "declared"
        return None


def public(interval):
    if interval is None:
        return {"seconds": "unknown", "samples": 0}
    lo, hi, count, source = interval
    return {"seconds": [round(lo, 1), round(hi, 1)], "samples": count, "source": source}


def simulate(ready, history, now, rank, holder, initial, bound, targets, nominated=None):
    """Replay one endpoint of the range, ranking again as service advances the clock."""
    pending = list(ready)
    elapsed, count, sources = initial
    reported = {}
    prior = holder
    while pending:
        if elapsed is None:
            for row in pending:
                if row["id"] in targets:
                    job = json.loads(row["job"])
                    reported[row["id"]] = (None, history.interval(job, False))
            break
        row = min(pending, key=lambda row: (row["id"] != nominated, rank(row, now + elapsed)))
        pending.remove(row)
        nominated = None
        job = json.loads(row["job"])
        warm = bool(prior and job.get("model") == prior and job.get("lane") != "sandbox")
        service = history.interval(job, warm)
        if row["id"] in targets:
            reported[row["id"]] = ((elapsed, count, sources), service)
        if len(reported) == len(targets):
            break
        if service is None:
            elapsed = None
        else:
            elapsed += service[bound]
            count = service[2] if count is None else min(count, service[2])
            sources = sources | {service[3]}
        if job.get("lane") == "sandbox":
            prior = None
        elif not job.get("transient"):
            prior = job.get("model")
    return reported
