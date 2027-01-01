---
audience: caller
covers: [tools/artpipe/refset.py, tools/artpipe/refrig.py, tools/artpipe/refpose.py, tools/artpipe/capabilities/refset/, workflows/artpipe/refset/, eval/artpipe/refset/build.py]
verified: 849f31f9f
---
# Reference sets for 3D modelling
Read when: building a gated character reference set.

Turning a character across views is still unreliable; inspect every view before accepting.

`refset` generates views for 3D modelling from one character image: orthographic A-pose turnaround, head views, 18 VRM 1.0 expressions, hands, feet, range-of-motion poses, items, clothing layers and material swatches. Yaw turns counter-clockwise (yaw 90 = character's left side facing image-left); full-body views share one canvas (figure height 0.86, ground line 0.95, matted onto `background_rgb` with `masks/`).

## Key files

- `workflows/artpipe/refset/modelsheet.json`: view specs; select subsets via `images` (names, `group:NAME`, `tag:NAME`; default `tag:core`).
- `workflows/artpipe/refset/styles/*.json`: target looks (`anime_3d_render`, `anime_realistic`, `anime_cel`).
- `workflows/artpipe/refset/acceptance.json`: gate limits and review policy.
- `tools/artpipe/capabilities/refset/` (`./art describe refset`), `tools/artpipe/refrig.py` / `refpose.py`, `tools/artpipe/set_registry.py` (`./art set`), `eval/artpipe/refset/`.

## Build a gated set

```sh
python eval/artpipe/refset/build.py --label NAME --input FRONT.png --style anime_3d_render \
    --description "$(cat description.txt)" --inventory inventory.json \
    [--views three_quarter=IMG side=IMG back=IMG] [--corpus identity_refs.json --corpus-outfit TAG] \
    [--turnaround-sheet] [--element-gate --refcheck] [--masks sam3|vlmsam] --candidates 3 --retries 1 --images tag:core
```

- `body_front` runs first and must pass before derived views. If needed, `head_front` runs next. Both use `--candidates` seeded tries, as do the groups in `--best-of-groups` (default body, base and head). Other views use `--other-candidates` (default 1). Each retries up to `--retries`. Unresolved views are omitted. Use `--resume` to continue or `--regate` to re-check.
- `--element-gate` masks inventory elements (`--masks sam3` default, or `vlmsam`; outputs `inventory.json`), running masked Klein edits on conflicting elements and regenerating whole views only when most elements conflict.
- `--refcheck` runs `dircheck` ([REFCHECK.md](REFCHECK.md)) and adopts fixes from its final pass using the view's existing matte when available. Findings are advisory under `refcheck_advisory`, since the check can flag sound views and miss a wrong turn angle. A final gate reverts any refcheck fix that breaks a gate; `complete` is true only when all views and the element gate pass.
- A kept front (`front_method: "keep"`) is never modified by refcheck, local fixes or redos. Local fixes on back views drop `front_only` items from prompts.

## Input rules

- Base views use a plain form-fitting full bodysuit. Use one source image and one look per set.
- Without `description` and `brief`, the `describe` role reads one sentence (age, build, skin/surface, hair) from `input`; without either, Klein often drifts in skin tone, age or species.
- Warns if cheek lightness drifts > 10/100 lighter or > 20/100 darker (cannot catch wrong age or DWPose-missed faces).
- With the default turn method, Klein mirrors the accepted front reference for the 180° view to guide one-sided details. Inspect front-only details.

## More

- [Gates, reviews and element checks](REFCHECK.md#gates-and-reviews)
- [Generating front and turned views](REFSET-VIEWS.md)
- [Poses from the approved front](REFSET-POSES.md)
- [Sharing sets with `./art set`](SETS.md)
