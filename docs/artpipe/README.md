---
audience: caller
covers: [tools/artpipe/main.py, tools/artpipe/capabilities/, tools/artpipe/contract.py, tools/artpipe/registry.py, tools/artpipe/runs.py]
verified: 4f35f1ff4
---
# Artpipe
Read when: starting any job with `./art`

Artpipe plans and runs 2D, sound, video and 3D jobs for a calling AI.
Keep code, installs, models, caches, jobs and outputs under the project root (`art.py`’s folder). <!-- policy -->

Most commands return one JSON object on stdout. Read `ok` and any `error`, `code` or `not_ok`. [Error codes](ERRORS.md) explains the fields. The process exits 0 when it reports `ok: true`, else 1, also for a rejected command line. `--help` prints usage. A signal stops a run after the manifest records the interruption: the exit code is 128 plus the signal number, without JSON. Progress goes to stderr as JSON lines.

## Ask the CLI before you guess

- `./art route` lists goals, tools, checks and complete recipes.
- `./art route GOAL` gives ways, guides, fit and a `brief` for `plan`. Bind `$source` with `--inputs '{"source":"input/photo.png"}'`. Use `--full` for the example job when available, or describe the work to find a goal.
- `./art describe KIND` gives fields, types and defaults. Use `--full` for variant costs, model terms and integrity details. `./art describe brief` and `./art describe inspect` cover those commands.
- `./art list` names every kind, alias and example job.
- `./art config` — detected facts, settings, roles, endpoints and problems; `--set KEY=VALUE` stores one, `--explain KEY` describes one, `--offline` skips endpoint and ComfyUI requests.
- `./art setup` asks questions and provides `--set` for answers. If nobody can answer, `./art setup --unattended` allows downloads within a disk-based cap and sets commercial use to `unsure`. A KIND or `--tools` installs separately. See [setup defaults](SETUP.md).
- `./art check` — the offline preflight of every example recipe in `workflows/artpipe/`, block manifests, model registry and docs lint; failures are under `errors`.
- `./art doctor` names ready goals, missing ones and the `next` command.
- `./art doctor --job JOB` gives [timing](TIMES.md#local-step-measurements), memory needs, runnability and missing requirements; `ok: false` lists its reasons in `not_ok`. Check each step’s `runnability` even when `ok` is true. `--full` adds installation and probe details. `./art install --dry-run --job JOB` checks pins and lists downloads without fetching. `ready` says whether dependencies are installed.

## The loop

1. **Brief**: `./art brief intake DIR IMAGE "NOTE"` takes reference images and notes in one call; `./art brief init DIR` starts the folder. `./art describe brief` lists the other actions.
2. **Plan.** `./art plan FILE --save NAME` saves a validated job and estimates the runtime. [A picture is made in stages](workflows/how-a-picture-is-made.md) with a look after each. Generated pictures have no automatic follow-up. [Clean-up and size](workflows/images.md#clean-up-and-size) are asked for in the brief.
3. **Run**: `./art run NAME` runs the saved job after it passes doctor. See [Runs](RUNS.md) for input forms, missing dependencies and run options.
4. **Status**: `./art status MANIFEST`, using the `manifest` path the run returned. `--outputs` lists completed named and typed outputs, `--full` the whole manifest, `--max-bytes` the summary budget.
5. **Recover**: `./art recover MANIFEST` plans the unfinished steps and verifies reused files; `./art retry MANIFEST` runs them again. Both need a failed, waiting or interrupted run.
6. **Review**: `./art inspect` answers measured questions about images and ranks two or more; `./art describe inspect` lists every check. Making pictures needs somebody who can see them: if you cannot, ask your user or an agent that can. `./art reviews show IMAGE` reads that image’s review log.
7. **Bundle**: `./art bundle MANIFEST ID…` stages selected deliverable outputs under `output/review`. Reports stay in the run.

Pin seeds, use unique step IDs and [reuse named outputs](CHAINING.md).

## Sound

Fast tempos can slow and lyric checks can mishear words. [Sound workflow](workflows/audio.md)

## Video

Lipsync can miss small or side-view mouths. [Video workflow](workflows/motion-video.md)

## 3D

Meshes can merge thin features or guess unseen backs. [3D workflow](workflows/3d.md)

## Where to read next

- [SETUP.md](SETUP.md) — installing, configuring endpoints or hardware
- [RELEASE-1.0.md](RELEASE-1.0.md) — checking the capabilities and known limits in 1.0
- [COMFY-APPS.md](COMFY-APPS.md) — your user wants to make pictures without you
- [RUNS.md](RUNS.md) — planning, running, recovering, chaining or bundling jobs
- [MODELS.md](MODELS.md) — choosing, swapping, tuning or downloading models
- [kinds/](kinds/) — one page per built-in kind; `./art route GOAL` names the page or the block's README under `guides`
- [BLOCKS.md](BLOCKS.md) — combining blocks, helpers and layers
- [TURN3D.md](TURN3D.md) — turning a flat picture, with clean results up to about 20 degrees
- [LAYERS.md](LAYERS.md) — splitting pictures into layers, exporting, animating
- [References and characters](workflows/references-characters.md) — building reference sets, character sheets or 3D characters
- [CHECKS.md](CHECKS.md) — choosing or reading a check
- [ERRORS.md](ERRORS.md) — reading a failure code
- [DECISIONS.md](DECISIONS.md) — checking project decisions
- [Runtime folders](WORKTREE.md) — using Git worktrees
- [Tools-only ZIP](PORTABLE.md) — moving Artpipe
- [Run internals](ARCHITECTURE.md) — tracing checks and provenance
- [Export formats](WEBFORMATS.md) — preparing files for an engine or the web
- [Workflows](workflows/) and [complete recipes](workflows/chains.md)
