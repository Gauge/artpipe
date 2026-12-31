---
audience: caller
covers: [tools/artpipe/checks/, tools/artpipe/inspect*.py, tools/artpipe/fastdiag*.py, tools/artpipe/glbcheck.py, tools/artpipe/wavcheck.py, tools/artpipe/qacheck.py, tools/artpipe/refcheck.py, tools/artpipe/dircheck.py, tools/artpipe/animqa*.py]
verified: 4f35f1ff4
---
# Checks
Read when: reading a QA check result or choosing a check

## How checks report

Step checks write JSON reports in output folders and return paths. Checks preserve the input files. Some options run local models and write additional outputs. `glbcheck` and `wavcheck` have `ok` and `warnings`; `glbcheck` warnings are informational, while `wavcheck` warnings make `ok` false. `qacheck` measures takes and returns `ranking` (no `ok` field); takes carry `hard_failures` that exclude them from `ranking`. `dircheck` reports `hard_failures` across directions and sets `ok` false when any exist.

## glbcheck

[GLB checks](kinds/glbcheck.md) measure container integrity, geometry and action readiness. Invalid structure can stop the step before the report.

## wavcheck

[WAV checks](kinds/wavcheck.md) measure levels, clipping, loop continuity and beat alignment. Read `warnings` before accepting a file.

## qacheck

[Take comparison](kinds/qacheck.md) ranks comparable images, frame sequences, audio or GLB files against your metric limits. The ranking excludes hard failures. Inspect eligible takes before choosing.

## refcheck

`refcheck` measures a multi-view character reference set element by element. Measurements use no AI/human judgement; loading an inventory without masks can generate them via default `sam3` (`masks=inventory` uses existing masks). Run it through `dircheck` with an inventory as `input`.

**What it catches:**
- Framing: edge crop; crown and sole rows against median of other views
- Rows: element/landmark top and bottom; exposed references, occluded ends checked directionally
- Mirror: back view against the flipped front view (common rotation axis), whole figure and per element
- Hull: per-row silhouette carving, reprojected; missing or extra figure and element labels
- Pairs: left against mirrored right: area, length, width profile, palette
- Palette: 3-colour Lab palette per element against the medoid view (CIEDE2000, kL=2)
- Counts: connected parts against the inventory, or against the other views
- Faults: specks, background spread, halo, banding, blur ratio, straight paste seams

**How to read it:**
Findings give view, element, metric, value, limit and `ok`; failing masked findings include `highlight` in `report.json`, and sheet/cell entries live in `failing.json`. Limits come from the spread measured on consistent sets and are never raised to make a set pass. See [reference checks](REFCHECK.md) for the full check table and limits.

## animqa

[Animation checks](kinds/animqa.md) flag timing and registration problems in sprite frames. Use the diagnostic sheets to find suspect frames and watch the animation at its intended speed.

## dircheck

[Direction checks](kinds/dircheck.md) measure how shape, palette, timing and pivots agree between views. With an element inventory, it can also run [reference checks](#refcheck).

## inspect

`./art inspect` answers measured questions about images and ranks two or more of them, returning measurements and verdicts and never images.

```
./art inspect turn_01.png turn_02.png --checks seams,palette --ref approved.png --brief brief/ --crop head --short
```

Each image comes back with `pass`, `verdict`, `score`, `fails` and its check measurements, and two or more images add `pick` and a `ranking`; `--short` keeps only verdicts, failures, reasons and ranks. `--checks` names the checks to run (`fast` and `all` also work, omitting it selects automatically), `--ref` compares against another image, `--brief` against a character brief, and `--crop` narrows to a box or a named region such as `head`.

### Fast diagnostics

`--diag` rapidly rules out functionally broken images on CPU, offline; it does not judge quality. Run it without `--style` by default; a declared style's narrower rows flag many more normal images. `--diag text` reports glyph-like lines, corner marks and overlays, and reads text when PP-OCRv4 weights are staged ([recognition cutoff](https://www.paddleocr.ai/main/en/version2.x/ppocr/blog/inference_args.html)).

```
./art inspect render.png --diag
./art inspect render.png --diag --style pixel_art
./art inspect a.png b.png c.png --diag noise,guidance --settings '{"cfg": 12, "steps": 6}'
./art inspect edited.png --diag --init source.png --settings '{"denoise": 0.45}'
```

Each image gets `groups` (file, catastrophic, noise, guidance, resolution, tone, sharpness, framing, matte, style, sheet; `input` with `--init`). Opt-in groups (`text`, `hands`, `body`, `prompt`, `quality`, `safety`) run only when named, and their ranges never produce findings. Each metric comes with:
- `value`
- `range`: the normal range of all reference images. A high-confidence pixel-art detection selects its coarse row; a declared `--style` selects that style's row.
- `range_of`: the row and sample count used for this metric
- `outside`: `low`, `high` or null
- `clean_outside`: fraction of held-out clean images outside that metric’s row
- `associated`: the settings known to move this metric, with their declared values

`findings` lists exact facts first (`kind: "fact"`: a truncated file, a black or magenta frame, JPEG pixel art, an aspect beyond the training buckets), then the metrics outside their range (`kind: "outside_range"`), furthest first. Each result's `clean_outside` is the held-out clean rate of any range finding. Without `--settings`, settings embedded in the PNG are read. Two or more images add a `batch` block with near-duplicate pairs. Nothing here passes or fails an image.

See `./art describe inspect` for every check with its output fields, cost and reliability, and the diagnostic groups.
