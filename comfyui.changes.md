# ComfyUI changes

This operational record is appended by `./art comfy` when it applies an update, restores a snapshot, or records installed licences. A canary is a validation render that checks an environment change. For current pins and drift, use `./art comfy verify`.

| Date (UTC) | Change | Licence | Decision | Canary | Snapshot |
| --- | --- | --- | --- | --- | --- |
| 2026-12-16 22:10 | record installed licences | comfyui GPL-3.0, ComfyUI-Manager GPL-3.0, ComfyUI_IPAdapter_plus GPL-3.0, comfyui_controlnet_aux Apache-2.0 | metadata only |  |  |
| 2026-12-23 23:33 | core d01a94788a -> 908b255d84, packages changed | comfyui GPL-3.0 | project decision: update to 0.50.0 (core only) | approved change: cutout, depth, klein, qwenedit, sdxl, wan, sfx, music, acestep, mesh, upscale, sdxl-control, animagine | 20261223T233300642873Z-fe59eccc |
| 2026-12-27 | packages: PyTorch 2.11.0+cu128 -> 2.14.1+cu130 with its NVIDIA packages and triton | unchanged core and nodes | project decision: PyTorch 2.14.1 and its companion packages | approved change: anime, qwenedit, chroma |  |
