# Artpipe

Artpipe runs local AI art generation and tooling workflows for any project, covering pictures, layers, sprites, sound, video and 3D. Make pictures, sound, video and 3D with `./art`, not with your own scripts or programs that no guide names. A result counts only when `./art status` names it.

Keep code, installs, models, caches, jobs and outputs under the project root (`art.py`’s folder). Preserve sources and accepted takes. Keep examples generic. Use only the brief’s style, identity and approved references. Check free space first. Generate, benchmark and download as needed. Any model may be downloaded and tested. Log each download’s source and license with `./art licenses --download ID`. Anima (`engine=anime`) requires non-commercial, non-production use.

1. Run `./art setup` and ask the user its questions. With nobody to answer, use `./art setup --unattended`.
2. Read the brief. [Intake supplied identity references](docs/artpipe/REFERENCES.md). Start with `./art route 'your goal'`. If it gives a menu, select a row with `./art route NAME --for 'your goal'`. Fill the returned `brief`. Name any deferred requests and choose model settings from liked ranges when shown. Use `./art describe KIND --field NAME` for one field. Repair with the source recipe when known. [Review each stage before ordering the next](docs/artpipe/workflows/how-a-picture-is-made.md).
3. Pass the filled brief as a JSON object or file to `./art plan JOB --save NAME --receipt`. Pin seeds, use unique step IDs and use the name returned by plan. [Reuse outputs](docs/artpipe/CHAINING.md).
4. Check `./art doctor --job NAME` and each step’s verdict. Preview downloads with `./art install --dry-run --job NAME`. Follow returned `setup_fix_cmd` or `fix_cmd`. Manage the shared server and `comfyui.lock.json` with [`./art comfy`](docs/artpipe/COMFY.md). Pin changes require a snapshot, a canary (small validation render) and rollback. Never stop or restart the server while another job uses it. Never clear another job.
5. `./art run NAME`. Use `--detach` when the calling shell has a time limit. Follow `next`. For failures, read status, `error.log` and prompt history. [Recover or retry](docs/artpipe/RUNS.md#status-and-recover).
6. Use `./art status RUN`, `./art next RUN/STEP` and `./art saw RUN/STEP TEXT`. If you cannot see pictures, say so and ask the user or an agent who can. Inspect at target resolution and playback speed. Deliver with `./art bundle MANIFEST ID…`, using only the `bundle` IDs from plan or status. Reports stay in the run. Self-review counts. Record reviewer, provenance, seeds, edits, rights and defects before promoting.

Without Bash use `python art.py`. Run `./art check` after changes. Keep this file short. Commit only your own reviewed files locally with Git. Never commit models, outputs or secrets, add a remote or push.

[Caller guide](docs/artpipe/README.md) · [Project decisions](docs/artpipe/DECISIONS.md) · [Development](docs/dev/)
