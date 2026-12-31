---
audience: caller
covers: [tools/artpipe/portable.py]
verified: 4f35f1ff4
---
# Copy Artpipe or audit installation links
Read when: moving or copying the project folder

Run `./art portable` from the project root to write a tools-only ZIP under
`output/portable/`. It includes the CLI, workflow data, setup pins, caller guides
and selected test files, along with the [ComfyUI screens](COMFY-APPS.md). Install runtime tools and weights separately after unpacking.
The export omits installed environments, ordinary user inputs, runs and model weights.

Without Bash, use `python art.py`. Set `ARTPIPE_PYTHON` to a suitable interpreter
if the launcher finds an older Python. See [runtime folders](WORKTREE.md) for where
the launchers store work.

## Link audit

- `./art portable --audit` lists installation symlinks, broken links and external
  targets. It scans without following directory links.
- Add `--models-only` to audit links in `comfyui/models` only. `--limit N` controls
  the size of returned lists and defaults to 20.
- After reviewing the preview, add `--apply` to convert absolute links whose
  targets are inside the root to relative links. Keep the undo record it returns.
- `./art portable --undo RECORD` previews restoring original link targets. Add
  `--apply` to carry out the restoration if the links still match the record.
