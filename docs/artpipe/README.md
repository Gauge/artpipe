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

1. **Set up.** Run `./art setup`. Start with `question` when present and use the `set` command for user answers. Follow `next` once setup has the required answers. See [setup and configuration](SETUP.md).
2. **Choose.** Run `./art route 'your goal'`. If it returns a menu, pick a first step and run `./art route NAME --for 'your goal'`. For two results, `./art route FIRST SECOND --for 'your goal'` returns both `jobs` in order. Use `photo_drawing` for a drawing based on a photo or `mesh` to rebuild an object from one photo. Follow `describe` or `more` to read the step’s description. Fill each `brief` and name any requests left for later. Choose a model and values from `liked` when shown. Use `./art route --full` for the catalogue, or add `--way` and the chosen row’s number to inspect one way. Use `./art describe KIND --field NAME` for one field.
3. **Plan and check.** Save a brief with `./art plan JOB --save NAME --receipt`. The receipt links to the job, full plan and next check. Pin seeds. Run `./art doctor --job NAME` for fit and `./art install --dry-run --job NAME` to verify pins and preview downloads.
4. **Run.** `./art run NAME` and follow `next`. Get named outputs with `./art status RUN --outputs`. Read [run, recovery and delivery](RUNS.md), [output references](CHAINING.md) and [error codes](ERRORS.md).
5. **Review.** `./art next RUN/STEP` lists picture follow-ups. Look at each stage before continuing. If you cannot see pictures, ask someone who can. `./art describe inspect` lists measured checks. Pass only plan or status bundle IDs to `./art bundle MANIFEST ID…`.

## Choose the task guide

- [Generate a picture in stages](workflows/how-a-picture-is-made.md), [split it into layers](LAYERS.md) or [build character references](workflows/references-characters.md).
- [Open 3D models in the local browser viewer](VIEW3D.md) or [shape, measure and verify a model with the 3D workbench](WORKBENCH.md).
- [Sound](workflows/audio.md), [video](workflows/motion-video.md), [three-dimensional workflows](workflows/3d.md) or [complete recipes](workflows/chains.md).
- [Models](MODELS.md), [building blocks](BLOCKS.md), [checks](CHECKS.md), [export formats](WEBFORMATS.md) and [capabilities and limits](RELEASE-1.0.md).
- [Use a local model as the calling agent](LOCAL-AGENT.md).
- [Project decisions](DECISIONS.md), [run internals](ARCHITECTURE.md), [shared worktree runtime](WORKTREE.md), [timing and fit](TIMES.md#local-step-measurements) and [tools-only copies](PORTABLE.md).
