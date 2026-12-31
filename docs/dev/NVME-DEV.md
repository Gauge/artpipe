---
audience: dev
covers: [tools/dev/nvme-art, tools/dev/nvme-stage, tools/dev/nvme-sync, tools/dev/runtime_view.py]
verified: 389757eb7
---
# Staged development
Read when: optionally using a local staged copy of the tools or models on a separate fast drive.

Set `ARTPIPE_DEV_ROOT` to the staging directory and `ARTPIPE_CANONICAL` to the canonical checkout, both absolute paths. The staging checkout goes in `repo` under the staging directory. Use a prepared staging environment with the launchers, test interpreter and cache it requires.

Keep `$D/repo` on clean `main`, with no remotes. <!-- policy -->

Here `D` means the staging directory. `nvme-sync refresh` updates the staging checkout from canonical main using a local fast-forward. It requires a clean staging main. `nvme-sync submit` copies a local branch to the canonical checkout. Supply the name of a local branch other than main.

Advance clean canonical main only after checking the tested commit.

Use `nvme-art` from a worktree to run with the staged runtime. It selects the project's Python and private model and tool views, while retaining the shared broker and output store. The [test process](process/TESTING.md) covers the offline test commands.

## Staged files

Use `tools/dev/nvme-stage --help` to list stages and their options. Check free space before copying. The scripts verify files and publish readiness receipts before exposing staged model copies. Check the selected model storage in `./art doctor --job JOB --full`.

  Download to a `.partial` name and rename only after verification. Log source and license. <!-- policy -->

- Keep the pinned ComfyUI installation separate. <!-- policy -->
  Only change it via `./art comfy` with a snapshot, isolated tests and managed rollback in its own scheduled window. <!-- policy -->

Stop only through Artpipe so the render lock, PID, owner and queue checks run. <!-- policy -->

## Preserving staged files <!-- policy -->

Keep staged files, canonical originals, reviewed commits and runtime outputs until explicitly retired. Preserve files available only in the staging directory before retiring it.
