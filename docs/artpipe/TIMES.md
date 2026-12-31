---
audience: caller
covers: [tools/artpipe/job_timing.py, tools/artpipe/broker*.py, tools/artpipe/comfy_memory.py, tools/artpipe/host_info.py, tools/artpipe/probe.py, tools/artpipe/capacity.py]
verified: 7752c897f
---
# Timing, hardware and capacity
Read when: assessing run time, memory, processor threads or Blender

## Local step measurements

Plan and doctor report seconds and `timing.steps`. `samples` counts comparable local runs for the expected warm or cold state. Zero means a fallback estimate. See `estimate_basis` and `fallback_scale` for reference values adjusted by host speed. `./art config --explain host_speed` describes the manual override.

`peak_mib` is observed graphics memory. Read `peak_samples` before relying on it. Polling can miss spikes. `worker_peaks_mib` distinguishes direct workers. A ComfyUI measurement needs a clean baseline. The estimates exclude broker wait. They do not grant a lease. Read [the queue](QUEUE.md) for current holders and [placement](MODELS.md#placement) for model alternatives.

## Host facts and budgets

Use `./art host` for processor, system memory, disk and card inventory. Use `./art doctor --job JOB` for the selected device and actual dependencies. Server unavailability and advice on memory are separate from missing files and unsupported devices. Check each step’s `runnability`. A small-card measurement can apply to matching default-size work. It does not establish fit for larger inputs or different placement.

`./art host --budget '{"min_vram_mib":12000,"min_ram_mib":24000,"min_disk_mib":20000}'` checks thresholds as advice. Graphics memory is assessed for one device, never pooled across cards. `./art host --help` describes the optional bounded CUDA allocation test. It takes the render lock.

## Cards with 8 GB

ComfyUI keeps in system memory what the card cannot hold. These jobs have run on a card with 8 GiB and 23 GiB of system memory. Larger pictures and longer clips need more.

| Work | Time | Peak MiB |
| --- | --- | --- |
| `image` at 1024 px with `klein`, `zimage` or `animagine` | 24 to 51 s | 6920 to 7600 |
| `pose` (Stable Diffusion XL with ControlNet), 1024 px | 42 s | 7308 |
| `mesh` from one picture | 168 to 232 s | 7366 |
| `video`, 17 frames at 1280 × 704, picture first | 177 s | 7470 |
| `music` with `acestep_base`, 19 s of sound | 56 s | 7256 |
| `upscale` from 1024 to 2048 px | 9 s | 1408 |
| `cutout` | 5 s | 2481 |

The clip left 2 GB of system memory free, so close other programs first. `sfx_moss`, `meshdetail` and the larger cutout and segment engines have no measured run on 8 GB.

## Processor threads and Blender

For workers that use the shared limit, set `ARTPIPE_THREADS` to a positive integer. The limit is capped at the available logical processors. Set this explicitly if a container quota leaves processor affinity unchanged.

Set `ARTPIPE_BLENDER` to an executable file for an explicit choice. An invalid override fails. With no override, Artpipe looks for Blender on `PATH`, then the Blender Flatpak launcher with network access disabled. Use `./art doctor --job JOB` to check availability before the run.
