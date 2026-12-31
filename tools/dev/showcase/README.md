# Showcase refresh helpers

Review-only scripts for checking and refreshing `output/showcase/*/showcase.json`. They do not change Artpipe tools.

- `staleness.py REPO` compares each example's recorded tool hashes with the current checkout and prints JSON rows per example.
- `replay.py run MANIFEST…` re-plans a recorded job on the current checkout. Inputs that would resolve inside the checkout are copied into the work folder first. Options the planner now rejects are dropped and recorded. `replay.py map KIND/ID…` prints old to new paths.
- `apply.py SPEC.json [--update]` checks that every path exists, then adds or replaces examples. It writes each showcase file atomically and logs the entries to `new.jsonl` for blind rating. Examples listed in `donottouch.json` are refused.
- `render.sh` runs Blender from flatpak. `animview.py` (the default) renders toon stills and frames of a charlook model with charlook's own review shading. `SCRIPT=orbitview.py` renders orbit stills of static GLBs, and with `layout` it places several GLBs into one review scene.

Environment: `ARTPIPE_HOME` (runtime home, default the checkout), `ARTPIPE_ART` (CLI wrapper), `SHOWCASE_WORK` and `SHOWCASE_REVIEW` (relative work and report folders), and `BLENDER_SCRATCH`.
