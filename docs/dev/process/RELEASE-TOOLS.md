---
audience: dev
covers: [setup.lock.json, comfyui.lock.json, tools/artpipe/setup_tools.py, tools/artpipe/setup_runtime.py, tools/artpipe/comfy_env.py, tools/artpipe/comfy_canary.py, tools/artpipe/comfy_window.py]
verified: 389757eb7
---
# Updating pinned tools
Read when: changing a setup pin or preparing a ComfyUI update.

## Setup pins

`setup.lock.json` declares the isolated setup tools. Use `./art setup --help` for stage selection. Test the candidate in an isolated runtime, preserve the working install, and record the source, licence and digest in the [licence ledger](../../artpipe/LICENSES.md). Run the affected tool's tests with both versions on the same inputs, verifying output format and supported behaviour (such as alpha, timestamps or sample rate).

## ComfyUI

A canary is a small verification job that checks a ComfyUI installation before acceptance. Use [managed ComfyUI](../../artpipe/COMFY.md) for the operational command sequence, and check `./art comfy --help` and `./art comfy update --help`. Use exact candidate refs for core and nodes.

1. Verify the active installation, save a snapshot and keep its ID. Preserve baseline canary records.
2. Stage the candidate through managed update and review licence, dependency and canary results. Staging can install into a temporary environment and render canary jobs without applying; a subset is diagnostic only and cannot pass the release gate.
3. Apply the same candidate only after it passes the gate. Offline switches require stopped servers; live switches stage before entering the managed queue window and restart servers. Golden changes requiring approval must follow the gate's approval instructions.
4. Verify active pins. On failure, roll back with the saved snapshot ID and confirm readiness before resuming work.

See [Testing](TESTING.md) for offline checks and [Merge](MERGE.md) for review.
