---
audience: caller
covers: [tools/artpipe/set_registry.py]
verified: 849f31f9f
---
# Sharing sets with `./art set`
Read when: publishing, reviewing, replaying or reusing a shared character reference set.

Keep one shared registry folder per character set under the canonical runtime home (for example `data/artpipe/sets/<name>/`) instead of private worktree folders. Read current slots from `registry.json` before generating and write candidates, reviews, acceptances and replays back via `./art set` (`./art describe set`).

## Registry layout

- `registry.json` (`artpipe.set_registry.v1`): policy and slot records (`accepted`, `candidate`, `rejected`, `status_detail`, `image`, `sha256`, `size`, `recipe`, `gate`, `reviews`, `replay`, `archive`).
- `images/<slot>.<ext>` and `recipes/<slot>.json`: accepted image and validated Artpipe recipe. External recipe inputs (including character briefs `brief.json` and all files they reference) bundle into `inputs/` so worktree removal never breaks a recipe.
- `candidates/<slot>/`: staged takes awaiting review or acceptance.
- `archive/<slot>/`: every replaced, superseded or rejected take (kept permanently).

## Workflow

```sh
./art set init data/artpipe/sets/hero --name hero --title "Hero 2D reference set" --source data/inputs/hero_source.png
./art set status data/artpipe/sets/hero
./art set add data/artpipe/sets/hero body_045 --image work/view_045.png --recipe work/job_045.json \
    --run 20261217T120000Z-a1b2c3d4 --seed 12 --gate work/gate.json --gate-key body_three_quarter \
    --group turnaround --label "45 deg 3q-front"
./art set review data/artpipe/sets/hero body_045 --reviewer blind-1 --type vlm --score 8.5 --control-score 2.0
./art set review data/artpipe/sets/hero body_045 --reviewer blind-2 --type vlm --score 9.0 --control-score 2.5
./art set accept data/artpipe/sets/hero body_045
./art set replay data/artpipe/sets/hero body_045 --priority 1
./art sheet data/artpipe/sets/hero --out output/checkpoints/C1-hero
```

## Policy rules

- `review` refuses blind reviews of gate failures.
- `accept` requires a validated rerunnable recipe file, a passing gate, and the policy's blind reviews (default: at least 2 blind reviews scoring `>= 8.0`; `--self` / `--type self` never count as blind). `init --min-reviews` sets the count (`>= 1`); recipe and gate requirements cannot be disabled.
- `reject` (`./art set reject REGISTRY SLOT --reason "..."`) archives a failed candidate without altering an existing accepted image.
- `import` migrates pre-registry assets and marks items lacking a validated recipe (or `--not-rebuildable`) as `"accepted, not rebuildable"`.
- `./art sheet` (or `./art set sheet`) reads a registry folder or `registry.json` directly: accepted slots show their images with status borders; unaccepted slots render as labelled empty cells.
