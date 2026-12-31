---
audience: caller
covers: [tools/artpipe/job_timing.py, tools/artpipe/broker*.py, tools/artpipe/comfy_memory.py]
verified: 4f35f1ff4
---
# Times and memory in plans
Read when: a plan or doctor report gives seconds or MiB

## Local step measurements

The broker database also records CPU and GPU steps by model configuration and input size class. The wall clock excludes broker wait. Failed steps and OOM attempts record faults. Cache hits and reused prompts supply no samples.

Plan and doctor report a `seconds` range in `timing.steps`. `samples` counts comparable local runs in the expected warm or cold class, with 0 for fallback. The range uses local observations after three runs in that class. ComfyUI warmth uses the broker's residency evidence.

Without local samples a step uses its reference profile cost when available, or the default range. Both use the host speed factor in `timing.host_speed` (rows show `fallback_scale`). A declared `host_speed` (`./art config --set host_speed=2.5`, or `ARTPIPE_HOST_SPEED`) scales GPU and CPU ranges. Otherwise the factor is the median ratio of local timed GPU runs (three or more per class) to the range they replace, bounded to 0.25–16 and applied to GPU steps. With no local runs it is 1 and `estimate_basis` labels the fallback figures as unscaled references. Cold model loads are added unscaled. The lookreview fallback also adds an unscaled verification allowance if its model files lack current digest records. The run manifest records actual model verification time per step as `model_verification_seconds`.

`peak_mib` in the timing summary is the highest observed VRAM use across both classes, or the second highest from three samples on. `peak_samples` gives the sample count. `worker_peaks_mib` lists what each direct GPU worker of the step took by itself. A worker counts as its whole process: the driver's figure for it, or torch's reserved peak plus the CUDA context measured once on that card where the driver names no process. Older records that held only torch's allocated memory give times but no peak. A ComfyUI peak requires a verified clean baseline and a sample while the prompt is outstanding. A flat memory reading after `/free` can still include loaded models. On CUDA, the recorder checks that total physical usage is near idle or that the driver reports only residual memory for the matching server process. Admission keeps the largest verified physical-memory sample for each graph configuration under the current measurement version. Polling can miss brief spikes, so these values are observed lower bounds, and the exclusive lease and OOM handling still apply.
