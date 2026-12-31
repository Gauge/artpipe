---
audience: dev
covers: [tools/dev/, tools/artpipe/paths.py, eval/artpipe/blocks/harness.py, AGENTS.md]
verified: 4f35f1ff4
---
# Developer guide
Read when: changing Artpipe code, tests, benches or docs. Start here before reading task-specific guides.

Artpipe is a command-line toolkit (`./art`) for 2D game assets, plus [sound, video and 3D](HELD-3D.md). Your job: change code, prove it with measured checks, keep docs true.

## Hard rules
- Keep code, installs, models, caches, jobs and outputs under the project root (`art.py`’s folder). Preserve sources and accepted takes. <!-- policy -->
- Commit only your own reviewed files locally with Git. Never commit models, outputs or secrets, add a remote or push. <!-- policy -->
- `comfyui.lock.json` pins ComfyUI. Change it only via `./art comfy` with snapshot, canary and rollback. Start or stop one shared ComfyUI at 127.0.0.1:8188 as needed. Never stop or restart it while another job uses it. Never clear another job. <!-- policy -->
- Log each download’s source and license in [LICENSES.md](../artpipe/LICENSES.md). Enforce technical safety limits (`.safetensors` only, never unpickle `.pt` or `.ckpt`, each download in a new empty folder, inspected with `python -I`, size checked against free disk space). Third-party images stay local and out of Git. <!-- policy -->
- Keep examples generic. Avoid tiers, phases, workflow presets and built-in policies. Original subjects only: no existing characters, franchises or named artists’ styles. <!-- policy -->
- Anima (`engine=anime`) requires non-commercial, non-production use. <!-- policy -->
- Automated runs rely on measured checks rather than manual image inspection; [process/WORKFLOW.md](process/WORKFLOW.md) covers review. <!-- policy -->
- Never loosen a check or reuse images to pass a result. <!-- policy -->
- GPU jobs run at `--priority 1`, grouped by model. Check free space first. <!-- policy -->

## Environment

Use a Git worktree and run commands from its root. The runtime home contains installed tools, models, caches, jobs and outputs. Check `./art config` for the resolved location. A linked worktree normally uses the main checkout's runtime home. `ARTPIPE_HOME` selects another one.

- If using an optional staging drive, use the [staged launcher](NVME-DEV.md) for staged models and tools. Bare Artpipe commands in a staged checkout share the canonical broker, render lock and output store. <!-- policy -->
- Without Bash, use `python art.py` in place of `./art`.
- Use the project interpreter for offline tests. Pick the interpreter before entering `eval/artpipe`.

  ```sh
  runtime="$(python3 tools/artpipe/paths.py)"
  PY="$runtime/comfyui/.venv/bin/python"
  test -x "$PY" || PY="$runtime/.venv/bin/python"
  cd eval/artpipe && "$PY" -m unittest test_corpus
  ```

Use the staged test environment if the runtime has one.

## Check and submit

Run from the checkout root. When using a staged runtime, use `"$ARTPIPE_DEV_ROOT/nvme-art"` for `./art` and `tools/dev/art-dev`. <!-- policy -->

1. Find the code in the [module map](map/README.md) and read the [work and review process](process/WORKFLOW.md).
2. Check the normal entry point. Use the [block and bench guide](blocks/README.md) for measured changes.
3. Update the docs whose `covers` include your changes.
4. Run `tools/dev/art-dev docs --lint` before [local review and integration](process/MERGE.md).
5. Run `./art check` and `tools/dev/art-dev test --changed`; keep the suite under 5 minutes. <!-- policy -->

## Read next

- [Development index](INDEX.md) for tests, tooling, designs and measurements.
- [Release scope](STATE.md), [known issues](KNOWN-ISSUES.md) and [follow-up work](ROADMAP.md) when choosing release work.
- [Caller guide](../artpipe/README.md) for using the tool and [project rules](../../AGENTS.md) for shared operations.
