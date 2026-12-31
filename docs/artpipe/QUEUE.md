---
audience: caller
covers: [tools/artpipe/broker*.py]
verified: 4f35f1ff4
---
# GPU and saved-job queues
Read when: a job is waiting or you want to run saved jobs in order

## GPU tickets

Worktrees that share a runtime home share the same GPU broker. Each ComfyUI
prompt and direct GPU operation gets a ticket. Each GPU has its own queue.
CPU steps bypass GPU admission.

- `./art queue` or `./art queue list` shows unfinished tickets. Add `--all` for terminal tickets.
- `./art queue status ID` reads the ticket ID from your progress event or run graph record.
  A ComfyUI prompt ID identifies the prompt separately.
- `./art run JOB --priority 2` sets the priority. Two is the caller default.
  Ready tickets go by priority and then submission time, with long waits gaining precedence.
- `./art queue cancel ID` requests cancellation of the named ticket or prompt.
  Check `cancelled` to see whether cancellation was confirmed.
- `./art cancel RUN` cancels an individual Artpipe run. Never clear another job.

Read `reason`, the resource estimate and the reported free memory. A ticket
short of memory can wait while others run. An idle managed server can unload
weights to free memory. See [who holds the card](CARD-HOLDER.md) and
[how times are estimated](TIMES.md#local-step-measurements).

If a run was interrupted, use `./art status RUN` and follow `next` or `collect`.
For details on waiting prompts and finished outputs, see [Runs](RUNS.md#status-and-recover).

`./art run JOB --share-gpu` lets supported CUDA cutout and SAM 3 workers share
a single NVIDIA card on POSIX when both jobs opt in and the broker has comparable
measurements. The broker checks that both reservations fit. Other work takes an
exclusive lease.

## Saved jobs

`./art queue add JOB` snapshots a validated job. `./art queue run` works through
saved jobs in the foreground. See `./art describe catalog` for options.
`./art queue status NUMBER` reads a saved job and its attempts.
`./art queue retry NUMBER` makes a failed saved job eligible for another attempt.
Run `./art queue run` to process it. A saved-job number is local to its checkout
and card. Check the card selector if two cards have the same number.
