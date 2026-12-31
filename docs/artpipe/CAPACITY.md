---
audience: caller
covers: [tools/artpipe/capacity.py]
verified: 4f35f1ff4
---
# Processor threads and Blender
Read when: limiting threads or choosing a Blender

`tools/artpipe/capacity.py` provides pure-stdlib CPU thread budgeting (`ARTPIPE_THREADS`) and Blender command resolution (`ARTPIPE_BLENDER`) with no runtime probing or benchmarks.

## CPU Thread Budget (`ARTPIPE_THREADS`)

- `capacity.available_cpus() -> int`: Returns affinity-aware logical CPUs (`os.sched_getaffinity(0)`), falling back to `os.process_cpu_count()`, `os.cpu_count()`, and `1`.
- `capacity.threads(default: int) -> int`: Uses `min(int(ARTPIPE_THREADS), available_cpus())` when set to a positive integer (rejecting zero, negatives, or non-integers with `ValueError`; blank is unset), else `min(available_cpus(), default)`.

| Consumer | Default | Wired Mechanism |
| --- | --- | --- |
| Blender Cycles CPU (`dirsprite`) | `12` | `dirsprite.py` writes `"threads": capacity.threads(12)` into `bake.json`; `dirsprite_studio.py` applies it. |
| Kokoro ONNX (`voice`, `engine="kokoro"`) | `4` | `sound.py` sets `cfg.intra_op_num_threads = capacity.threads(4)`. |
| Qwen3-TTS (`voice`, `engine="qwen"`) | `8` | `sound.py` passes `ARTPIPE_QWEN_THREADS=str(capacity.threads(8))`; `qvoice.py` applies `torch.set_num_threads(...)`. |

```sh
ARTPIPE_THREADS=4 ./art doctor --plan voice
```

## Blender Discovery (`ARTPIPE_BLENDER`)

`capacity.blender_command(env=None, root=None)` resolves Blender in order:
1. `ARTPIPE_BLENDER` path override (expands `~`; must be an existing executable file or raises `ValueError` with no silent fallback).
2. `blender` on `PATH`.
3. `flatpak` on `PATH` launching `org.blender.Blender` with `--unshare=network` and optional `--filesystem=<root>` / `--env=K=V`.
4. Raises `RuntimeError` if none are found.

`capacity.blender_available()` is wired into `./art doctor` (and `./art doctor --job <job>` for `lathe`/`dirsprite` steps). When Flatpak is selected, `doctor` also checks `flatpak info org.blender.Blender`.

```sh
ARTPIPE_BLENDER="$(command -v blender)" ./art doctor --job workflows/artpipe/space-lathe.json
```

## Limits

- `capacity.blender_available()` checks executable permissions or launcher presence without executing Blender; thread defaults are not benchmarked per host.
- Container CFS CPU quotas that do not restrict process affinity masks are not parsed; set `ARTPIPE_THREADS` explicitly in capped containers.
