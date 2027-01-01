---
audience: dev
covers: [tools/dev/, tools/artpipe/paths.py, eval/artpipe/blocks/harness.py, AGENTS.md]
verified: 96a19ab96
---
# Developer guide
Read when: changing Artpipe code, tests or documentation.

Artpipe runs local AI art generation and tooling workflows for any project. Use it through a calling agent, by hand with `./art`, or in ComfyUI. The [caller guide](../artpipe/README.md) covers pictures, layers, sprites, sound, video and [three-dimensional assets](HELD-3D.md).

## Find the code and test your change

1. Find the entry point and its tests in the [module map](map/README.md). For a new capability, follow [Adding a block](process/NEW-BLOCK.md).
2. Reproduce the fault with a focused test. Use the [testing guide](process/TESTING.md) to check the normal entry point. For measured changes, use the [block and bench guide](blocks/README.md).
3. Update docs whose `covers` name the changed code. Run `tools/dev/art-dev docs --lint`. Follow [local review and integration](process/MERGE.md).
4. Use the [work and review process](process/WORKFLOW.md) for validation and the [development index](INDEX.md) for other tools.
5. Run `./art check` and `tools/dev/art-dev test --changed`; keep the suite under 5 minutes. <!-- policy -->

## Environment

`./art config` reports the runtime home. Linked Git worktrees normally share the main checkout's runtime, including installed files and settings. Check it before changing settings or installed files. `ARTPIPE_HOME` selects a different runtime. Without Bash use `python art.py`. For a single offline test module, select the project interpreter before entering the test directory. Replace `test_corpus` with the module you need.

```sh
runtime="$(python3 tools/artpipe/paths.py)"
PY="$runtime/comfyui/.venv/bin/python"
test -x "$PY" || PY="$runtime/.venv/bin/python"
cd eval/artpipe && "$PY" -m unittest test_corpus
```

- If using an optional staging drive, use the [staged launcher](NVME-DEV.md) for staged models and tools. Bare Artpipe commands in a staged checkout share the canonical broker, render lock and output store. <!-- policy -->

Run from the checkout root. When using a staged runtime, use `"$ARTPIPE_DEV_ROOT/nvme-art"` for `./art` and `tools/dev/art-dev`. <!-- policy -->

### Startup reporting

Standalone commands call `startup_env.disable_reporting()` before third-party imports. Load ONNX through `startup_env.load_onnxruntime()` even in optional modules. Rebuilt environments need `startup_env.REPORTING_OFF`. Keep offline mode separate for requested downloads.

- [ONNX Runtime 1.32](https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/Privacy.md#disabling-telemetry) needs `ORT_DISABLE_TELEMETRY=1` before initialization. Its API can miss the first event.
- Hugging Face Hub 2.7.0 reads `HF_HUB_DISABLE_TELEMETRY=1` (also Xet) and `HF_HUB_DISABLE_UPDATE_CHECK=1` (CLI updates) in `constants.py`. The separate agent registry probe in `utils/_detect_agent.py` respects the launcher's `HF_HUB_OFFLINE=1`.
- AlbumentationsX 2.7.5 defaults to reporting in `core/analytics/settings.py` and honors `ALBUMENTATIONS_NO_TELEMETRY=1`.
- ComfyUI checks package versions locally. Artpipe excludes legacy Manager from managed starts.

Preview authorized downloads. With an empty cache, verify only the requested source and required redirects or storage hosts receive requests. Check the file hash and license record. Repeat the job offline.

## Hard rules

A canary is a small job that checks the pinned ComfyUI installation before it is accepted.
Use `./art run JOB --priority 1` for the queue priority below. The [job queue guide](../artpipe/QUEUE.md) explains shared graphics processor reservations and locks. The [new capability guide](process/NEW-BLOCK.md) explains how tool settings keep caller choices explicit.

- Keep code, installs, models, caches, jobs and outputs under the project root (`art.py`’s folder). Preserve sources and accepted takes. <!-- policy -->
- Commit only your own reviewed files locally with Git. Never commit models, outputs or secrets, add a remote or push. <!-- policy -->
- `comfyui.lock.json` pins ComfyUI. Change it only via `./art comfy` with snapshot, canary and rollback. Start or stop one shared ComfyUI at 127.0.0.1:8188 as needed. Never stop or restart it while another job uses it. Never clear another job. <!-- policy -->
- Log each download’s source and license in [LICENSES.md](../artpipe/LICENSES.md). Enforce technical safety limits (`.safetensors` only, never unpickle `.pt` or `.ckpt`, each download in a new empty folder, inspected with `python -I`, size checked against free disk space). Third-party images stay local and out of Git. <!-- policy -->
- Keep examples generic. Avoid tiers, phases, workflow presets and built-in policies. Original subjects only: no existing characters, franchises or named artists’ styles. <!-- policy -->
- Anima (`engine=anime`) requires non-commercial, non-production use. <!-- policy -->
- Automated runs rely on measured checks rather than manual image inspection; [process/WORKFLOW.md](process/WORKFLOW.md) covers review. <!-- policy -->
- Never loosen a check or reuse images to pass a result. <!-- policy -->
- GPU jobs run at `--priority 1`, grouped by model. Check free space first. <!-- policy -->

For release work, check the [scope](STATE.md), [known issues](KNOWN-ISSUES.md) and [open work](ROADMAP.md).
