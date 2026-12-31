---
audience: caller
covers: [tools/artpipe/set_registry.py]
verified: 4f35f1ff
---
# Sharing sets with `./art set`
Read when: publishing or reusing a finished set

## Shared set registry (`./art set`)

Keep one shared registry folder per character set under the canonical runtime home (for example
`data/artpipe/sets/<name>/`) instead of storing accepted views or recipes in private worktree
folders. Every worker reads the current slots from `registry.json` before generating and writes
candidates, reviews, acceptances and replay checks back through `./art set`.

A registry folder holds:
- `registry.json` (`artpipe.set_registry.v1`): set policy and every slot (`status` in `accepted`,
  `candidate` or `rejected`; `status_detail`, marking pre-registry items without a rerunnable
  recipe as `"accepted, not rebuildable"`; `image`, `sha256`, `size`; `recipe` with `file`,
  `output`, `runs`, `seeds` and `edits`; `gate`; `reviews` with `reviewer`, `type`, `blind`,
  `score` and optional `control_score`; `replay`; pending `candidate`; and `archive`).
- `images/<slot>.<ext>` (extension preserved) for accepted slots, plus `recipes/<slot>.json` for
  rebuildable ones: the current accepted image and, when rebuildable, its validated Artpipe recipe.
  External input files referenced by a recipe are bundled into `inputs/` when added or accepted, so
  worktree removal never breaks a recipe.
- `candidates/<slot>/`: staged candidates awaiting review or acceptance.
- `archive/<slot>/`: every replaced accepted image, superseded candidate or rejected take, kept
  with its metadata and never deleted.

Workflow:

```sh
# 1. Create a shared registry once, or inspect what is already accepted and missing
./art set init data/artpipe/sets/hero --name hero --title "Hero 2D reference set" --source data/inputs/hero_source.png
./art set status data/artpipe/sets/hero

# 2. Stage a candidate with its rerunnable Artpipe job file and gate result
./art set add data/artpipe/sets/hero body_045 --image work/view_045.png --recipe work/job_045.json \
    --run 20261217T120000Z-a1b2c3d4 --seed 12 --gate work/gate.json --gate-key body_three_quarter \
    --group turnaround --label "45 deg 3q-front"

# 3. Record sequential blind reviews on gate passes only (reviewing a gate fail is refused)
./art set review data/artpipe/sets/hero body_045 --reviewer blind-1 --type vlm --score 8.5 --control-score 2.0
./art set review data/artpipe/sets/hero body_045 --reviewer blind-2 --type vlm --score 9.0 --control-score 2.5

# 4. Accept (refused without a validated recipe file, a gate pass and the required blind reviews)
./art set accept data/artpipe/sets/hero body_045

# 5. Replay a slot's recipe and measure final-pixel distance against the stored image
./art set replay data/artpipe/sets/hero body_045 --priority 1

# 6. Render a checkpoint sheet directly from the registry (or use ./art set sheet)
./art sheet data/artpipe/sets/hero --out output/checkpoints/C1-hero
```

- `accept` refuses any candidate missing a rerunnable Artpipe recipe file, a passing gate result,
  or the blind reviews required by `policy` (default: at least 2 blind reviews, all scoring `>= 8.0`;
  `--self` or `--type self` reviews are recorded but never count as blind). `init --min-reviews` sets
  the count, at least 1; the recipe and gate requirements cannot be switched off.
- `reject` (`./art set reject REGISTRY SLOT --reason "..."`) moves a failed candidate into
  `archive/<slot>/` without disturbing any existing accepted image on that slot.
- `import` (`./art set import REGISTRY SLOT --image PATH ...`) migrates pre-registry assets with
  their report provenance and automatically marks items without a validated Artpipe recipe (or
  flagged `--not-rebuildable` due to one-off scripts) as `"accepted, not rebuildable"`.
- A recipe input that is a character brief (`brief.json`) is bundled with the files it names
  (references, prepared views, extract crops and masks) under `inputs/<hash>-<folder>/`, keeping its
  layout, and replays stage it the same way. Other files in the brief folder are left out.
- `./art sheet` accepts a registry folder or `registry.json` directly (and a journey sheet row may
  set `"from": "data/artpipe/sets/hero"`). Accepted slots show their stored images with status
  borders; unaccepted slots draw as labeled empty cells, never stand-ins.
