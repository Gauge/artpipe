---
audience: caller
covers: [tools/artpipe/broker*.py, tools/artpipe/lease_ram.py, tools/artpipe/memory_room.py, tools/artpipe/job_queue.py, tools/artpipe/callers.py, tools/artpipe/segment.py, tools/artpipe/detached_run.py]
verified: 7752c897f
---
# Graphics processor and saved-job queues
Read when: your job is waiting or you want to run saved jobs in order

## Graphics processor tickets

Worktrees sharing a runtime share the broker. Each graphics processor has its own queue. ComfyUI and direct card work use tickets. A capacity retry can reuse a ticket. Processor-only steps run by `./art queue run` use a separate lane and share the same main-memory admission check.

- `./art queue list` lists tickets. `./art queue status ID` takes the ticket ID from progress or the run graph. `./art queue cancel ID` cancels a ticket from this checkout. Use `--other-project` only for an explicitly intended cancellation. Check `cancelled` for confirmation.
- `./art run JOB --priority 2` sets caller priority. Handoffs and places held between steps can change the order. Ordinary ready tickets are ranked by priority and submission time, with tickets aged at least 180 seconds ranked first by arrival.
- When a lease ends, a ready peer at the same priority can take the next turn before the same caller continues its series. Siblings with a recorded outer caller share one series. The nominated ticket still checks current GPU and main-memory capacity.
- `./art run JOB --share-gpu` is an opt-in for supported CUDA cutout and SAM 3 on POSIX systems outside benchmark groups. Sharing requires a ready first ticket, room on the card and in system memory, and a live peer on the same card when sharing with another job.

## Who holds the card

Read `reason`, `holder` and `warning` in run or ticket status. Check the estimated requirements and free memory. A shortfall can leave one job waiting while another runs. `gpu_idle_seconds` reports sampled low use. `overdue` combines idleness with longer-than-usual runtime. Loading and offload can look idle. Ask the caller before intervening. Never clear another job.

A stalled segmentation worker can time out between pictures. The broker can end an eligible worker on Linux after a confirmed caller exit. A detached run can outlive its launcher. A ComfyUI prompt can outlive its client. Read run status and follow `next` or `collect`. See [recovery](RUNS.md#status-and-recover) and [resource estimates](TIMES.md).

## Main memory

Admission reads the host's available main memory under a lock shared by the CPU and GPU lanes. It sets aside the part of each active reservation still to be used and keeps headroom even when the job is alone. The default is one eighth of installed memory, from 1 to 10 GiB. A 16 GiB host keeps 2 GiB, and a 32 GiB host keeps 4 GiB. Use `./art config --set ram_headroom_mib=10240` to set it for the whole runtime. `./art queue status` shows available memory and headroom.

Completed leases record a sampled process-tree peak. Matching work and size use the largest recent reading plus 20 percent, rounded up to 256 MiB. The readings can correct an estimate before an already queued step starts. Work with an unknown input size may use readings to raise its estimate. Weights, helper measurements, and declared needs inform first runs. Unweighted work with no estimate reserves half the host's RAM, within 4 to 16 GiB. An estimate never expires into permission to start below the reserve.

Processes outside Artpipe reduce the available memory sampled before a grant. Independent processes can still allocate after admission. On Linux, prefix a builder, fitter, Blender job or test command with `./room` to reserve its expected growth. From another folder use the path to `room` in your worktree. The command retains its directory, output and exit status.

Use `./room --ram-mib 8192 --size 4k -- blender -b model.blend` to give a first estimate and identify comparable runs. `--tool NAME` supplies a stable label for shell wrappers or inline code. The memory profile also includes the executable and thread settings. A waiting command reports each new wait category on stderr. The CPU-lane ticket stays held until the command and its descendants exit. If the caller exits, its guardian stops and reaps the command tree before the queue can reclaim the ticket. Nested saved CPU steps in the same runtime use the enclosing ticket. GPU queue work inside the command still needs its own card ticket.

## Saved jobs

`./art queue add JOB` snapshots an existing job file. Pass the path returned by plan or a checkout-local file. `./art queue run` processes saved jobs in the foreground. `./art queue status NUMBER` shows attempts. `./art queue retry NUMBER` requires a failed job with at most three attempts recorded. Run the queue again to process it. Saved numbers are local to the checkout and card. Check the selector if cards have the same number. See `./art describe catalog` for selectors.
