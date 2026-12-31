---
audience: caller
covers: [tools/artpipe/callers.py, tools/artpipe/broker*.py, tools/artpipe/segment.py, tools/artpipe/detached_run.py]
verified: 4f35f1ff4
---
# Who holds the card
Read when: a job waits long, or the card is idle although a job holds it

`./art status RUN` and `./art queue status ID` give a waiting job a `reason`. It names the holder, its callers, how long it has held the card, and whether the card is idle. `holder` gives the same as fields. From three sampled minutes of low utilization, the running and waiting jobs show the holder in `warning`. `./art queue list` shows this warning even when nobody is waiting.

- `gpu_idle_seconds`: sampled utilization stayed at or below the reported threshold for that interval. Reported from three minutes on, on a single NVIDIA card.
- `overdue`: the card is idle and the holder has run more than three times as long as such a job usually takes at most. It may hang. Ask whoever started it.

An idle card never ends a job. Loading, offloading and processor steps leave it idle too.

A `segment` worker that finishes no picture for about 150 seconds after its turn has come ends itself. That search fails with a timeout and the card is free. A long batch is not cut off while pictures get done.

## When the caller is gone

The lease of a model worker lists its callers in `job.callers`, the outermost first. The worker checks once a second for a confirmed caller exit or a closed warm-helper connection. Scheduling delays can postpone the check. On Linux an eligible waiting job can stop a worker after observing its caller gone for five seconds, provided the current lease, process identity and kernel lock agree. The broker reports `caller exited` when it can confirm that cause.

A run started with `--detach` drops its inherited caller chain and can go on after its launcher exits. Its model workers answer to the detached runner. A ComfyUI prompt can finish after its client leaves so its picture can still be collected. Use `./art queue cancel ID` to request cancellation.
