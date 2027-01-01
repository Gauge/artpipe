# Lean Pixal3D loading

Set `loading: "lean"` and `model: "pixal3d"` to generate a textured GLB
from one transparent cutout on Linux with CUDA. The worker uses the configured
local ComfyUI installation and pinned Pixal3D weights in a private process.
Preview the required downloads with `./art install --dry-run --job JOB` and
check readiness with `./art doctor --job JOB`.

For `front` plus `left`, `back` or `right` views in the same framing, choose
`loading: "comfy"` with `model: "pixal3d"`. For the standard single-view
ComfyUI route, choose `loading: "comfy"` and `model: "mesh"`.

Look at the inferred sides and inspect topology before delivery. See the
[mesh guide](../../../../docs/artpipe/kinds/mesh.md#geometry-memory-and-recovery)
for reports, triangle targets and recovery.
