# copyreview

Screen images against supplied local collections using perceptual hashes and OpenCV templates.

Read when: screening candidate images against an authorized local reference collection for visual similarity or copied marks.

## Usage and modes

Supply `takes` and at least one reference list with its threshold: `works` (requires `max_distance`, 0–63) or `signatures`/`logos`/`wordmarks` (requires `min_match`, 0–1). Run `./art run workflows/artpipe/copyreview.json` for a bundled example, or plan directly:

```sh
./art plan '{"goal":"copyreview","takes":["$image"],"works":["$reference"],"max_distance":6,"seed":17}' --inputs '{"image":"input/take.png","reference":"input/ref.png"}' --save copy-check
```

- **Whole works:** 63-bit grayscale discrete cosine transform (DCT) hash across the whole image, its mirror and crops down to 70% (`max_distance` around 10 suits most pictures; `match` reports which region hit).
- **Marks (`signatures`, `logos`, `wordmarks`):** normalized edge correlation across `scales` using tightly cropped templates with visible edges; rectangles are `[x,y,width,height]` in candidate pixels.
- **Shortlist:** set `shortlist` with `works` to pre-rank candidates using Qwen3-VL-Embedding-2B (`qwenembed` weights, 5,300 MiB video memory on `cuda`; marks stay exhaustive; see `workflows/artpipe/shortlist.json`).

## Limits

Set `max_flags` to gate total flags. Rotations beyond a few degrees, crops below 70% and re-lettering can escape detection; similar layouts can cause false positives, and shortlisting can miss matches.

## Review

Review flagged pairs and rectangles at native size. A local comparison cannot establish rights.

Run `./art describe copyreview --full` for fields, defaults, outputs and requirements.
