# copyreview

Screen images against supplied local collections using perceptual hashes and OpenCV templates.

Run `./art run workflows/artpipe/copyreview.json`. Supply only authorized image lists.
For whole works, max_distance flags up to that many different bits in a 63-bit grayscale DCT hash. 10 suits most pictures, unrelated ones start at about 12. The smallest distance over the whole picture, its mirror image and its parts down to 70 percent counts, and `match` says which.
For signatures, logos and wordmarks, min_match flags the strongest normalized edge correlation per cropped template.
Scales multiply template dimensions. Rectangles are [x,y,width,height] in candidate pixels. Alpha is composited over gray.
Set each applicable threshold explicitly. max_flags gates the total. Copies turned by more than a few degrees, crops below 70 percent and re-lettering can escape detection.
Similar layouts can trigger false positives. Use tightly cropped references with visible edges.
Optional shortlist selects the top K works per take. Ties follow input order. Marks are always checked exhaustively.
Search can miss matches. Set device and max_edge for embedding inference. See workflows/artpipe/shortlist.json.

## Example brief

```json
{"goal": "copyreview", "takes": ["$image"], "works": ["$reference"], "max_distance": 6}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe copyreview --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `takes` | list of `image` | Required |  |
| `works` | list of `image` | Optional | Requires max_distance. Supply at least one of works, signatures, logos or wordmarks. |
| `signatures` | list of `image` | Optional | Requires min_match. |
| `logos` | list of `image` | Optional | Requires min_match. |
| `wordmarks` | list of `image` | Optional | Requires min_match. |
| `max_distance` | `int` · 0 to 63 | `null` | Required with works. |
| `min_match` | `num` · 0 to 1 | `null` | Required with signatures, logos or wordmarks. |
| `scales` | `list` | `[1]` | Nonempty list of positive finite scale factors. |
| `max_flags` | `int` · at least 0 | `null` |  |
| `shortlist` | `int` · at least 1 | `null` | Requires works. Rank references per take by Qwen3-VL-Embedding-2B cosine similarity before detailed checks (needs torch, torchvision, transformers and qwenembed weights; 5300 MiB VRAM on cuda). |
| `device` | `str` · `"cpu"`, `"cuda"` | `"cpu"` |  |
| `max_edge` | `int` · at least 32 | `1024` |  |
| `embed_prompt` | `str` | `"Represent the user's input."` |  |

## Outputs

Primary file `copyreview.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `copyreview.json` | `copyreview` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `flags` | <= `max_flags` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 1 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Review flagged pairs and rectangles at native size. A local comparison cannot establish rights.

Use `./art describe copyreview --full` for integrity overrides.
