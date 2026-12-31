---
audience: caller
covers: [tools/artpipe/refcheck*.py, tools/artpipe/element_masks.py, eval/artpipe/refcheck/knownbad.py]
verified: 4f35f1ff
---
# Reference set checks
Read when: a character reference set fails a check

`tools/artpipe/refcheck.py` measures a multi-view character reference set element by element. Checks
and deterministic fixes use no AI or human judgement; mask loading can invoke a segmentation backend
below. Run it through `dircheck` with an inventory as `input` (see [dircheck](kinds/dircheck.md)).

## Input

An `artpipe.char3d.inventory/1` JSON file contains:
- `views`: each with `id`, `image` and `yaw` (orthographic turntable; 90 shows the character's left side).
- `elements`: each with `id`, `layer`, `side`, `pair`, `pair_differs`, a `canonical` description, and
  `views` mapping each view to its `mask`, `removed`, `count` and `grade`.

Mask handling:
- With `masks` omitted, existing mask files in the inventory are used; if none are present, `refcheck`
  masks elements with SAM 3 (`DEFAULT_BACKEND = "sam3"`, `sam3.safetensors` under `python -I`; SAM
  License bans military, ITAR, weapons and nuclear uses).
- Pass `"masks"` as `"sam3"`, `"vlmsam"`, `"grounded_sam2"` or `"florence2_sam2"` to `dircheck`
  (optional `mask_threshold`, default `0.5`, and `mask_min_threshold`, default `0.15`) to generate or
  replace masks, or `"masks": "inventory"` to require pre-built masks only.
- Masks graded `wrong` or `merged` still count as figure, but no element check uses them.
- When several elements share an identical mask in a view, only the element whose mask is largest in
  its other views keeps it.

## Checks and their limits

Every finding reports view, element, metric, value, limit and optional highlight mask; failures also
name a sheet and cell in `failing.json`.

| Check | Measures | Limit |
|---|---|---|
| framing | crop at frame edge; crown and sole rows vs median of views | 0 px at edge; 0.006 of figure height |
| rows | top and bottom of each element and landmark (occluded ends checked one-sided) | 0.006 |
| mirror | back view vs flipped front view (whole figure and per element) | xor 0.06; element 0.0035 |
| hull | per-row silhouette carving reprojected; missing or extra figure/element labels | 0.0035; label 0.35 |
| pairs | left vs mirrored right: area, length, width profile, palette | 0.12, 0.012, 0.25, ΔE 6 |
| palette | 3-colour Lab palette per element vs medoid view (CIEDE2000, kL=2) | ΔE 6 |
| counts | connected parts vs inventory or other views | 0 |
| faults | specks, background spread, halo, banding, blur ratio, straight paste seams | 0 px, 0.03, 0.04, 0.05, 0.45, 0.13 |

## Fixes

Each pass writes to `pass-N/` (views, masks, cutouts, highlights, `report.json`, `failing.json`, and
sheet layouts `breakdown*-layout.json`). Deterministic fixes run one at a time:
- reframe a view to shared crown and sole lines
- clear specks
- recolour an element inside its mask
- mirror the passing side of a pair

A fix is kept only if re-measuring reduces failures without adding new ones; rejected fixes list the
failures they would add. Remaining failures with highlight masks get a grown repair mask and prompt
(`repair/VIEW_mask.png`) for masked repair (framing and speck failures are skipped). Proportions are
never pulled toward real anatomy.

## Sheets

Each pass writes sheet layouts (`./art sheet pass-N/NAME-layout.json --out DIR`, cells ≥ 768 px
tall, coordinates on, red borders on failing cells, metric values in captions):
- `breakdown`: full reference row and check-highlights row across all views.
- `breakdown-TYPE[-n]`: up to four elements of one type per sheet, two rows per element (element
  alone and character with element removed), zoomed to mask bounds + 25% margin (≥ 512 px short
  side) with a full-figure locator strip on the right.
- Missing images render as empty labelled cells; `failing.json` maps every failure to its sheet and cell.

## Known-bad proof

`eval/artpipe/refcheck/knownbad.py INVENTORY OUT --case …` corrupts one view (pixels and masks) and
records which checks catch it, whether fixes repair it and the mean pixel difference. Cases:
`shorten`, `recolour`, `remove`, `scale`, `speck`, `stretch`, `ground`.

## Limits

- Without an inventory, white clothing on a white backdrop cannot be separated from background; with
  one, every mask counts as figure.
- In close crops where the figure covers >5% of the frame border, specks, background and halo are
  unmeasured.
- Element masks must be visible-pixel masks; grade `wrong` or `merged` masks so element checks skip them.
- The hull cannot see thin concavities; occlusion order is inferred per view and falls back to
  inventory layers.
- Facial details such as eye marks are not measured without their own masks.
