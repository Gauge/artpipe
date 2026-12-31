---
audience: caller
covers: [tools/artpipe/refset.py, tools/artpipe/capabilities/refset/, workflows/artpipe/refset/, tools/artpipe/refbrief.py, tools/artpipe/refbrief_intake.py, tools/artpipe/refbrief_check.py, tools/artpipe/refbrief_steps.py, tools/artpipe/refbrief_job.py, tools/artpipe/refbrief_image.py, tools/artpipe/refbrief_board.py, tools/artpipe/refcheck.py, tools/artpipe/looklock.py, tools/artpipe/set_registry.py, tools/artpipe/refset_feet.py, tools/artpipe/refset_poseagree.py, tools/artpipe/refset_rotation.py, tools/artpipe/refset_turnangle.py]
verified: 849f31f9f
---
# Workflows: References and characters
Read when: building character briefs, reference sets or character sheets.

## Entry points

- `./art brief` (stage 0 command, not a route goal): builds `brief.json` (`artpipe.character_brief/1`) from supplied reference images. Run `./art describe brief` for actions/roles and `./art doctor --job brief` for weights.
- `character` (`./art route character`): `image` alias at 832×1216 on ComfyUI GPU; requires `prompt`, outputs `@asset/pass-01.png` (manual review only).
- `refset` (`./art route refset`, `./art describe refset --full`): generates turnaround, head views, expressions, `sheet.png`, `palette.png` and `refset.json` (`artpipe.refset.result.v1`) on ComfyUI GPU; requires `input` plus `style`, `style_file` or `brief` (only Qwen-Image-Edit or Klein engines are accepted by `refset.load_style`).

```sh
./art brief intake DIR sheet.png "outfit from this sheet" art.png "style only" --approve agent
./art plan '{"goal":"refset","input":"input/front.png","style":"anime_realistic","images":["group:body","head_front"]}' --save refset-core
```

## Character brief and grading

`./art brief intake` adds images, splits sheets, assigns roles and writes `brief.json` (rerun with no images to re-measure). `art_style` and `render_look` are single-source roles; colour-reading roles (`skin_tone`, `colours`, `hair`, `outfit`, `accessories`, `art_style`, `render_look`, `lighting`) are never colour-corrected. `./art brief approve` without role IDs refuses while any conflict is open (settle with `./art brief decide` first; `--changes TEXT` withholds approval).

`./art brief check BRIEF IMAGE ...` grades views: `figure`, `items` and `style` always block; `colours`, `accents`, `hair`, `proportions`, `pose` and `hands` are advisory unless passed to `--blocking GATE,...|all`. `./art brief recolour` fixes failing item colours inside masks.

## Gated sets, registries and checks

- **Gating:** run `"$PY" eval/artpipe/refset/gate.py RUN/STEP/refset.json --input REF.png [--out gate.json]` (limits and review policy live in `workflows/artpipe/refset/acceptance.json`). `eval/artpipe/refset/build.py` runs the best-of-N loop, feeds accepted `body_front`/`head_front` back as `canon_body`/`canon_head`, and leaves unresolved views out. Measure finished sets with `eval/artpipe/refset/measure.py`; check reviewer agreement with `./art reviews trust`.
- **Element checks:** pass an `artpipe.char3d.inventory/1` file to `dircheck` for element-level checks and deterministic fix passes ([REFCHECK.md](../REFCHECK.md), [CHECKS.md](../CHECKS.md#refcheck)).
- **Shared registry:** manage accepted slots, recipes, blind reviews and replays with `./art set` ([SETS.md](../SETS.md)) and render checkpoint sheets with `./art set sheet` or `./art sheet`. Cross-run looks (`look`) default to `seed_policy: "step"` and single-LoRA weight 0.75 (`./art describe looklock`).

## Limits

- Inspect every turned view before accepting; character turns from `refset` are unreliable.
- With a `brief`, a Qwen-Image-Edit front accepts at most three images (drop `brief_crops` or `control` beyond that).
- One-character gates remain advisory: "one-character gates (`hair`, `accents`, `proportions`, `pose`, `hands`) remain advisory until validated across styles" (`docs/artpipe/DECISIONS.md`). <!-- policy -->

## Where to read next

- [REFERENCES.md](../REFERENCES.md) — intake and character brief (`./art brief`)
- [REFSET.md](../REFSET.md) — gated reference sets (`refset`)
- [REFCHECK.md](../REFCHECK.md) — turnaround checks, gates and review log (`dircheck`, `./art reviews`)
- [SETS.md](../SETS.md) — shared set registry (`./art set`)
- [SHEETS.md](../SHEETS.md) — labelled checkpoint sheets (`./art sheet`)
- [CHARACTERS.md](../CHARACTERS.md) — 3D character chain, turnarounds and expressions
- [SIX-STEPS.md](../SIX-STEPS.md) — six-step character folder (`./art character`)
