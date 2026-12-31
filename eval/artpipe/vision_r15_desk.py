"""Round 15: run the shipped local gate (tools/artpipe/picture_gate.py, bf16 weights through Transformers) over a request file of vision_r15.py.

Works in short GPU leases through the shared queue (--per-lease pictures each), writes every answer as it arrives, and a restart asks only the rest.
Rows have the vision_r15 answer format, so `vision_r15.py gate` and `score` read them. Unreadable answers are kept as errors with one try."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools/artpipe")]
import vision_r15 as R  # noqa: E402


def lease_run(todo: list[dict], fh) -> None:
    import gc
    import picture_gate as G
    import torch
    import vision_detail
    from broker_runner import gpu
    from capabilities.lookreview.run import local_answers, make_room, read_image

    need = G._need()
    job = {"model": G.MODEL, "transient": True, "resources": {"vram_mib": need, "estimated": True, "seconds": 8 * len(todo)}}
    images = ((G.PROMPT, [vision_detail.fit(read_image(q["images"][0]["path"]), G.CAP)]) for q in todo)
    with gpu(job, 1, None):
        make_room(need)
        try:
            t0 = time.time()
            answers = local_answers(images, "cuda", max_tokens=G.LOCAL_TOKENS, sampling={**G.SAMPLING, "seeds": [q["seed"] for q in todo]})
            for q, text in zip(todo, answers):
                fs = R.parse(text, [0, 0, 1, 1])
                rec = {k: q[k] for k in ("rid", "item", "look", "sample")} | {"at": time.strftime("%F %T"), "error": None if fs is not None else "unparsed",
                                                                              "raw": text[-20000:], "secs": round(time.time() - t0, 2)}
                fh.write(json.dumps(rec | ({"findings": fs} if fs is not None else {})) + "\n"); fh.flush()
                t0 = time.time()
        finally:
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("requests"); p.add_argument("--out", required=True); p.add_argument("--per-lease", type=int, default=100)
    a = p.parse_args()
    reqs = json.loads(Path(a.requests).read_text())
    done = {r["rid"] for r in R.rows_of(a.out)}
    todo = [q for q in reqs if q["rid"] not in done]
    with open(a.out, "a") as fh:
        for n in range(0, len(todo), a.per_lease):
            lease_run(todo[n:n + a.per_lease], fh)
            print(json.dumps({"done": len(done) + min(len(todo), n + a.per_lease), "of": len(reqs)}), flush=True)


if __name__ == "__main__":
    main()
