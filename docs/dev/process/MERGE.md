---
audience: dev
covers: [tools/dev/nvme-sync, tools/dev/testrun.py, tools/dev/docs_tool.py, tools/artpipe/main.py]
verified: 389757eb7
---
# Merge
Read when: submitting or integrating a change.

Run `./art check` and `tools/dev/art-dev test --changed` from the worktree root. Use the [staged launcher](../NVME-DEV.md) if your checkout uses a staged runtime.

Keep the suite under 5 minutes (300 second budget). Commit only your own reviewed files locally with Git. Never commit models, outputs or secrets, add a remote or push. <!-- policy -->

Give the reviewer the commit, checks and any open failures. The integrator reviews and combines local commits, runs the full offline suite on the combined tree and tests the caller's normal entry point for affected flows. Repeat the checks after resolving a conflict.

Use `tools/dev/art-dev docs --stale` to find pages that cover changed files. Preserve review evidence under the runtime home before retiring a worktree. For worktree-to-checkout transfers see [Staged development](../NVME-DEV.md).
