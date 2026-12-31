---
audience: caller
covers: [tools/artpipe/refbrief*.py]
verified: 4f35f1ff
---
# Character brief: grading generated views
Read when: running `./art brief check`

## Grading generated views (`./art brief check`)

```sh
./art brief check BRIEF IMAGE ... [--view front] [--mask IMAGE=MASK] [--phrase ITEM=PHRASE] [--out DIR] [--blocking GATE,...|all]
./art brief recolour BRIEF IMAGE --out FIXED.png [--mask MASK]    # local fix, recorded in FIXED.json
```

Runs one SAM 3 batch and one DINOv3 pass for all images and returns compact JSON per role plus
`fails`. All limits are provisional until validated across varied styles. `figure`, `items` and
`style` always block. `colours`, `accents`, `hair`, `proportions`, `pose` and `hands` are advisory
(listed under `advisory_fails`); pass `--blocking colours,pose` or `--blocking all` to make them
block.

| Check | Measure | Limit | Notes |
|---|---|---|---|
| `figure` | frame edge touch; DWPose ankles (0.4) and ankle-to-sole height against brief | in frame; foot ≥ 0.5 of brief | Catches cropped figures and missing feet |
| `colours` | CIEDE2000 of each palette item's median Lab (SAM 3 mask; outlines under L\* 18 omitted on lighter items) against `merged.palette` | 10 | Advisory; can produce false fails across styles |
| `items` | each item's mask share against `item_share` of its brief share | 0.25 | Items found only by a marked box are reported |
| `hair` | SAM 3 hair at 1024 px figure height vs style source's hair: hue IQR and tone peak (share in busiest 9-L\* window) | hue IQR ≤ 1.5× source (floor 4°), tone peak ≥ 0.75× | Catches mottled or airbrushed hair; does not measure strand shape |
| `proportions` | median relative difference of item-edge split ratios against brief's `item_rows` | ≥ 3 edges; median ≤ 0.08 | Thin margin |
| `accents` | per clothing item (excluding hair), share of off-palette chromatic pixels (≥ ΔE 25 from item median) in 30° hue bins | ≥ 0.4 of source share (`accent_min` 0.005) | Uses off-palette rule because thin trims differ between masks |
| `pose` | elbows and wrists from hip centre (fraction of height) against pose role | 0.045 | Advisory |
| `hands` | SAM 3 "hand" pixels: median colour against pose source's hands and figure share ≥ 0.5 of source | ΔE 10 | Catches dark/gloved or fused hands |
| `style` | soft-shading share per figure quarter (outlines removed) vs style source, nearer to it than other whole-figure sources | 2.0× | Measures render look, not authorship (`dino_bands` reported only) |
| `face` | DINOv3 cosine of face crop to face role's crop | reported only | Does not reliably separate faces on its own |

Use `--phrase ITEM=PHRASE` when a brief's phrase misses an item in the target style.

`recolour` shifts each failing item onto the brief's colour by one Lab offset inside its mask
(assigning each pixel to the smallest mask holding it; outlines under L\* 18 stay on lighter items,
dark items shift whole). It writes the masks and a replayable CPU `edit` step beside the output.

## Making a view from the brief

Pass `brief` to `refset` with `front_method: generate`: `input` is the pose and outfit source,
followed by the brief's other sources with their assigned roles and optional `brief_crops` (`face`,
`expression`, `style:hair`, ...). The prompt carries items, palette (names and hex), proportions and
style/render/lighting text; the view's own expression replaces the brief's. Set `brief_images: false`
to use text and targets only. Without `style`, `engine` picks Klein or Qwen-Image-Edit.

With `brief`, the front pose skeleton (and `front_method: arms_edit`) uses each arm's
shoulder-to-wrist angle from the brief's pose role rather than the default 45° A-pose.
`brief_hands: true` passes each hand crop from the pose source to the arms-edit hand pass; it is off
by default because close-up hand colour still drifts against flat design sheets. On painted fronts,
`hand_repair` often fails `hand_check` and shifts wrists past the `pose` limit; select hands with
the `hands` check instead.

Back to [REFERENCES.md](REFERENCES.md).
