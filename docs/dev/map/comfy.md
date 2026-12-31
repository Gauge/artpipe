---
audience: dev
covers: [tools/artpipe/comfy_*.py, tools/artpipe/supplied_graph.py, tools/artpipe/qwen_env.py]
verified: 5cb620e86
---
# ComfyUI integration
Read when: changing graph submission, server management or ComfyUI pins.

- `comfy_cli.py` registers the command namespace. `comfy_env.py` manages the pinned environment, snapshots and updates. `comfy_canary.py` runs reference jobs and compares fingerprints. See [Updating pinned tools](../process/RELEASE-TOOLS.md).
- `comfy_server.py`, `comfy_launch.py` and `comfy_unit.py` manage the local server. `comfy_sandbox.py` handles the sandbox for trial nodes. `comfy_reconcile.py` looks for completed responses after a client exits.
- `comfy_graphs.py` and `supplied_graph.py` are graph integration points. Follow [image generation](image-gen-edit.md) for generation graphs and [runs](runs.md) for scheduling.
