---
audience: caller
covers: [tools/artpipe/host_info.py, tools/artpipe/probe.py]
verified: 4f35f1ff4
---
# Host facts and budget checks
Read when: reading `./art host`

`./art host` (`tools/artpipe/host_info.py` + `tools/artpipe/probe.py` + `main.py`) reports host CPU, RAM, disk, and GPU inventory with advisory budget checks and an opt-in bounded CUDA memory smoke test. `./art doctor --job <job>` runs the same device fallback and advisory check against each selected model profile's `budget`, keeping GPU (`devices`, `vram_mib`) and `warnings` when ComfyUI is offline and reporting unreachable ComfyUI separately via `server_error`.

## Usage

```sh
./art host
./art host --budget '{"min_vram_mib":12000,"min_ram_mib":24000,"min_disk_mib":20000}'
./art host --cuda-mib 64
./art doctor --plan upscale
```

## Output Fields

| Key | Type | Source |
| --- | --- | --- |
| `os`, `arch`, `python` | `str` | Normalized OS, CPU architecture, and Python version |
| `cpu_threads` | `int \| null` | Affinity-aware logical threads (`os.sched_getaffinity`, else `os.cpu_count`) |
| `ram_mib` | `int \| null` | Host physical RAM (`/proc/meminfo`, `os.sysconf`, macOS `sysctlbyname`, Windows `GlobalMemoryStatusEx`) |
| `ram_available_mib` | `int \| null` | Available RAM from ComfyUI system stats or the operating system |
| `devices[].pcie` | optional `dict` | Negotiated and maximum link generation and lane counts from `nvidia-smi` when the adapter can be matched |
| `disk_free_mib` | `int \| null` | Free MiB on the filesystem containing the project root |
| `devices` | `list[dict]` | ComfyUI `/system_stats` (`name`, `type`, `vram_mib`, `free_mib`, `shared_memory`), falling back to `nvidia-smi` (`probe.nvidia`) when ComfyUI is offline or reports none (`doctor` emits name list `devices` and `vram_mib` even offline) |
| `comfyui`, `warnings` | `bool`, `list[str]` | In `host`, whether loopback ComfyUI answered plus advisory budget warnings; in `doctor --job`, ComfyUI version string when online or `server_error: "ComfyUI offline"` when unreachable (kept separate from `devices`, `vram_mib`, and budget `warnings`) |
| `render_lock` *(optional)* | `dict` | `doctor` reports a busy GPU lock with the holder’s PID, command name and elapsed seconds when known. A hold over ten minutes adds a warning. The check never waits for or interrupts a job. |
| `cuda_test` *(optional)* | `dict` | Included only with `--cuda-mib N` (`1..1024`): bounded `libcuda`/`nvcuda` allocation, 3-point readback verification, and immediate free under `render_lock()` |

## Advisory Budget Rules (`host_info.budget`)

- Accepts only explicit non-negative finite keys `min_vram_mib`, `min_ram_mib`, and `min_disk_mib`; returns warnings and never blocks execution.
- Evaluates the **best single GPU** (preferring dedicated GPUs over integrated/shared ones), never aggregate multi-GPU VRAM.
- [Explicit placement](OFFLOAD.md) uses the selected step's cost row. Doctor checks RAM, VRAM and disk independently and skips zero GPU requirements. Shortages are advisory. Missing loader inputs and unmet server flags are errors.
- Warns when required metrics or GPUs are missing, when free or total VRAM is below `min_vram_mib`, or when the selected device uses integrated/shared memory (`cpu`, `mps`, or common iGPU/APU names).

## Cards with 8 GB

ComfyUI keeps in system memory what the card cannot hold. A need measured on a larger card is what the model takes when there is room. A model record names a default run on a smaller card under `requires.ran_on`. `doctor` then shows that peak instead of the larger need and says so in `memory_source`. This holds up to the default size, length and batch of one: a larger picture or a longer clip is judged by the larger need. An out-of-memory error on this machine still wins, and a chosen `offload` keeps its own figures.

Example runs on a card with 8 GiB and 23 GiB of system memory. These timings and peaks describe the measured jobs. Use doctor for your own job.

| Work | Time | Peak MiB |
| --- | --- | --- |
| `image` with Klein, 1024 px | 24 s | 7600 |
| `image` with `zimage`, 1024 px | 51 s | 7260 |
| `image` with `animagine`, 1024 px | 37 s | 6920 |
| `pose` (SDXL with ControlNet), 1024 px | 42 s | 7308 |
| `mesh` from one picture | 168 to 232 s | 7366 |
| `video`, 17 frames at 1280 × 704, picture first | 26 s for the picture, 151 s for the film | 7470 |
| `music` with `acestep_base`, 19 s of sound | 56 s | 7256 |
| `upscale`, 1024 to 2048 px | 9 s | 1408 |
| `depth` | 3 s | 434 |
| `cutout` | 5 s | 2481 |

`retexture`, `skybox`, `maskparts` and `region_variant` ran there too with their default engines. The film left 2 GB of system memory free, so close other programs first. Workers with their own process, such as `sfx_moss`, `meshdetail` and the larger cutout and segment engines, have no default run on 8 GB, so `doctor` keeps the need they declare.
For an optional local picture reviewer, check its memory needs with doctor.

## Limits

- **Offline GPU visibility**: When ComfyUI is offline, both `host` and `doctor` fall back to `probe.nvidia()` via `nvidia-smi` (so `doctor --job` keeps `devices`, `vram_mib`, and budget `warnings`, reporting `server_error: "ComfyUI offline"` separately when ComfyUI nodes are needed); non-NVIDIA GPUs (AMD ROCm, Apple MPS, Intel) appear only when ComfyUI is running.
- **Bounded CUDA test**: `--cuda-mib` requires `1..1024` MiB, refuses allocations above one quarter of free VRAM or leaving `< 512 MiB` free, and tests NVIDIA driver memory only (no model loads).
- **Advisory accuracy**: Shared-memory detection is heuristic; `ram_mib` reports host physical RAM rather than container cgroup caps; real peak VRAM depends on offload, quantization, resolution, and batch size.
- On native Windows, guided setup started ComfyUI on the processor. See the
  [Windows guide](SETUP-WINDOWS.md). Windows graphics cards, Blender workers on Windows and
  hardware checks on macOS are unverified.
