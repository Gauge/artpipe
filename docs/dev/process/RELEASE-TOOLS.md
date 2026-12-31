---
audience: dev
covers: [setup.lock.json, comfyui.lock.json, tools/artpipe/setup_tools.py, tools/artpipe/setup_runtime.py, tools/artpipe/comfy_env.py, tools/artpipe/comfy_canary.py, tools/artpipe/comfy_window.py]
verified: 4f35f1ff4
---
# Updating pinned tools
Read when: changing a setup pin or preparing a ComfyUI update.

## Setup pins

`setup.lock.json` declares the isolated setup tools. Use `./art setup --help` for stage selection. Test the candidate in an isolated runtime, preserve the working install, and record the source, licence and digest. Run the tests for the affected tool with both versions on the same inputs. Check the output format and the behavior the tool supports, such as alpha, timestamps or sample rate. The [licence ledger](../../artpipe/LICENSES.md) records the sources.

## ComfyUI

Use [managed ComfyUI](../../artpipe/COMFY.md) for the operational command sequence. Read the checkout's own `./art comfy --help` and `./art comfy update --help` when reviewing a change. Use exact candidate refs for the core and any nodes under review.

1. Verify the active installation, save a snapshot, and keep its ID. Preserve the baseline canary records.
2. Stage the candidate through the managed update. Review licence, dependency and canary results. Even without applying, staging can install into a temporary environment and render canary jobs. A subset is diagnostic and cannot pass the release gate.
3. Apply the same candidate only after it passes the gate. The offline switch requires stopped servers. The live switch stages before entering the managed queue window, then restarts the servers. Any golden changes requiring approval must follow the gate's approval instructions.
4. Verify the active pins. If the update needs reversal, use the managed rollback with the saved snapshot ID. Check readiness before resuming work.

See [Testing](TESTING.md) for offline checks and [Merge](MERGE.md) for review.
