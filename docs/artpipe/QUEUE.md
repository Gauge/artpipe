---
audience: caller
covers: [tools/artpipe/broker*.py, tools/artpipe/job_queue.py, tools/artpipe/callers.py, tools/artpipe/segment.py, tools/artpipe/detached_run.py]
verified: 7752c897f
---
# Graphics processor and saved-job queues
Read when: your job is waiting or you want to run saved jobs in order

## Graphics processor tickets

Worktrees sharing a runtime share the broker. Each graphics processor has its own queue. ComfyUI and direct card work use tickets. A capacity retry can reuse a ticket. Work requiring no card bypasses admission.

- `./art queue list` lists tickets. `./art queue status ID` takes the ticket ID from progress or the run graph. `./art queue cancel ID` also takes the ticket ID, separate from the ComfyUI prompt ID. Check `cancelled` for confirmation.
- `./art run JOB --priority 2` sets caller priority. Handoffs and places held between steps can change the order. Ordinary ready tickets are ranked by priority and submission time, with tickets aged at least 180 seconds ranked first by arrival.
- `./art run JOB --share-gpu` is an opt-in for supported CUDA cutout and SAM 3 on POSIX systems outside benchmark groups. Sharing requires a ready first ticket, room on the card and in system memory, and a live peer on the same card when sharing with another job.

## Who holds the card

Read `reason`, `holder` and `warning` in run or ticket status. Check the estimated requirements and free memory. A shortfall can leave one job waiting while another runs. `gpu_idle_seconds` reports sampled low use. `overdue` combines idleness with longer-than-usual runtime. Loading and offload can look idle. Ask the caller before intervening. Never clear another job.

A stalled segmentation worker can time out between pictures. The broker can end an eligible worker on Linux after a confirmed caller exit. A detached run can outlive its launcher. A ComfyUI prompt can outlive its client. Read run status and follow `next` or `collect`. See [recovery](RUNS.md#status-and-recover) and [resource estimates](TIMES.md).

## Saved jobs

`./art queue add JOB` snapshots an existing job file. Pass the path returned by plan or a checkout-local file. `./art queue run` processes saved jobs in the foreground. `./art queue status NUMBER` shows attempts. `./art queue retry NUMBER` requires a failed job with at most three attempts recorded. Run the queue again to process it. Saved numbers are local to the checkout and card. Check the selector if cards have the same number. See `./art describe catalog` for selectors.
