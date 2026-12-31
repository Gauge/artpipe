---
audience: caller
covers: [tools/artpipe/main.py, tools/artpipe/capabilities/, tools/artpipe/contract.py, tools/artpipe/registry.py, tools/artpipe/runs.py]
verified: 7752c897f
---
# Artpipe
Read when: starting a job with `./art`

Use Artpipe for local AI art generation and tooling workflows in any project. Work through a calling agent, by hand or in [ComfyUI](COMFY-WORKFLOWS.md).
Keep code, installs, models, caches, jobs and outputs under the project root (`art.py`’s folder). <!-- policy -->

Most commands return one JSON object on standard output. Read `ok` and any `error`, `code` or `not_ok`. Exit status is 0 for success, 1 for failure or invalid arguments, and 128 plus the signal number for an interrupted run, which returns no JSON. Progress goes to standard error as JSON lines.

1. **Set up.** Run `./art setup` and use its `set` command for user answers. See [setup and configuration](SETUP.md).
2. **Choose.** `./art route` lists goals. `./art route GOAL` gives ways and fit. Run its selected `--way N` command for settings and terms. `./art describe KIND` gives a sample plan and review. Add `--field NAME` for one field or use `./art describe KIND --full` for the contract.
3. **Plan and check.** `./art plan JOB --save NAME` validates a brief or step list. Pin seeds. Check `./art doctor --job NAME`, including each step’s `runnability`. Use `./art install --dry-run --job NAME` to verify pins and preview downloads. Follow returned fix commands when needed.
4. **Run.** `./art run NAME` and follow `next`. Get named outputs with `./art status RUN --outputs`. Read [run, recovery and delivery](RUNS.md), [output references](CHAINING.md) and [error codes](ERRORS.md).
5. **Review.** `./art next RUN/STEP` lists picture follow-ups. Look at each stage before continuing. If you cannot see pictures, ask someone who can. `./art describe inspect` lists measured checks. Pass only plan or status bundle IDs to `./art bundle MANIFEST ID…`.

## Choose the task guide

- [Generate a picture in stages](workflows/how-a-picture-is-made.md), [split it into layers](LAYERS.md) or [build character references](workflows/references-characters.md).
- [Sound](workflows/audio.md), [video](workflows/motion-video.md), [three-dimensional workflows](workflows/3d.md) or [complete recipes](workflows/chains.md).
- [Models](MODELS.md), [building blocks](BLOCKS.md), [checks](CHECKS.md), [export formats](WEBFORMATS.md) and [capabilities and limits](RELEASE-1.0.md).
- [Project decisions](DECISIONS.md), [run internals](ARCHITECTURE.md), [shared worktree runtime](WORKTREE.md), [timing and fit](TIMES.md#local-step-measurements) and [tools-only copies](PORTABLE.md).
