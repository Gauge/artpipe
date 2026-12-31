---
audience: caller
covers: [tools/artpipe/comfy_window.py]
verified: 4f35f1ff4
---
# Change ComfyUI beside running servers
Read when: ComfyUI or its packages change while other jobs use the servers. The change gate itself is in [COMFY.md](COMFY.md).

```sh
./art comfy update --to REF [--packages FILE] --live --apply --approve NOTE --accept FAMILY…
./art comfy rollback SNAPSHOT --live
```

The update stages and checks the candidate before reserving a window on the affected cards:

1. Running steps end. Waiting jobs keep their places on every card.
2. The servers stop, the install switches, and the servers start again as they were.
3. The queues go on.

A server that does not come up on the new build brings the old one back in the same window. If the cards do not come free together, nothing changes: the first free card waits a minute for the others, then its queue goes on until the next attempt.
A `run` started inside the window is refused with `ComfyUI is not running`. One that already runs waits.
Name the snapshot for `rollback`, because a rollback saves one too and the newest may be the state you want to leave.

`--accept` beside `--approve` names the only families whose picture may change. Any other difference stops the change before the window, and only the named ones are recorded. Without it the approval covers every difference. Rollback puts the former goldens back.
A family without a golden, or whose probe has changed, needs one from the installed build first:

```sh
./art comfy sandbox canary --record --live --families FAMILY…
```
