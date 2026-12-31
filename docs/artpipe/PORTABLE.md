---
audience: caller
covers: [tools/artpipe/portable.py]
verified: 7752c897f
---
# Copy Artpipe or audit installation links
Read when: moving or copying the project folder

Run `./art portable` from the project root to write a tools-only ZIP under `output/portable/`. It includes the command-line tool, workflow data, setup pins, caller guides, selected tests and [ComfyUI templates](COMFY-WORKFLOWS.md). Install tools and weights after unpacking. Keep user inputs and outputs separately. The archive omits them and the installed environments and weights.

Without Bash, run `python art.py`. See [shared runtimes](WORKTREE.md) for where Artpipe stores work.

## Link audit

- `./art portable --audit` reports relative, absolute and broken links without following directory links. Add `--models-only` to inspect only `comfyui/models`.
- After checking the preview, add `--apply` to convert absolute links whose targets are inside the root. Keep the returned undo record.
- `./art portable --undo RECORD` previews restoration. Add `--apply` to restore original link targets if the links still match the record.
