---
audience: caller
covers: [tools/artpipe/refbrief*.py]
verified: 849f31f9f
---
# Character brief: format, checks and grading
Read when: reading `brief.json`, reviewing intake flags, or grading generated views with `./art brief check`.

## Intake flags and brief format (`artpipe.character_brief/1`)

| Flag | Measure | Default | Notes |
|---|---|---|---|
| `colour_cast` | median a\*b\* of lightest 10% near-neutral pixels | 5.0 | Corrected only when no colour-reading role uses the image |
| `soft` | detail lost in 2× round trip over edge strength | 0.14 | Catches blur and heavy enlargement |
| `small` | region pixels vs role minimum (`MIN_PX`, `--min-figure-px`) | per role | Proposes upscaling only when a style-suitable upscaler is known |
| `cut_off` / `hidden` | edge touch; DWPose ankles/hands < 0.4 or `--ask` | any / 0.4 | `hidden` skipped on cut-off views; DWPose can miss floor-length covered feet |
| `low_pose` / `text` | single-figure pose < 0.35; detached glyph rows | 0.35 | Watermarks over the figure need `--ask` |
| `split` | `cut`, `aspect`, `height_spread`, `people` | – | Flags equal-column splits, over-joined parts, unfiltered callouts |

`brief.json` stores `schema: "artpipe.character_brief/1"`, `name`, `title`, `references` (`file`, `source`, `sha256`, `size`, `licence`, `note`, `ignore`, `flags` with `kind`/`view`/`severity` `info|warn|block`/`detail`, `views` with `box`/`offset`/`file`/`label` `front|back|side|three-quarter|unknown`/`yaw`/`status`, `prepare` with `background`/`split`), `roles` (`id`, `role`, `ref`, `view`, `region`, `items`, `priority`, `ignore`, `status` `proposed|approved|corrected|rejected`, `note`, `by`), `answer_keys` (`ref`, `view`, `use`), `facts` (`text`, `source`, `item`, `colour`), `targets` (`role`, `ref`, `view`, `priority`, `status`, `values`, `files` in view pixels; `views.VIEW.offset` maps to the reference), `merged` (`palette` `hex`/`lab`/`from`, `proportions`, `style_from`), `conflicts` (`topic`, `values`, `difference`, `limit`, `decision`, `reason`, `status` `proposed|open|approved|corrected`), `gaps` (`what`, `why`, `plan`, `status`), `gap_plan`, and `approval` (`status` `pending|approved|changes`, `reviewer`, `at`, `notes`).

## Grading generated views

```sh
./art brief check BRIEF IMAGE ... [--view front] [--mask IMAGE=MASK] [--phrase ITEM=PHRASE] [--out DIR] [--blocking GATE,...|all]
./art brief recolour BRIEF IMAGE --out FIXED.png [--mask MASK]
```

`check` runs one SAM 3 batch and one DINOv3 pass across all images. `figure`, `items` and `style` always block; `colours`, `accents`, `hair`, `proportions`, `pose` and `hands` are advisory (`advisory_fails`) unless named in `--blocking`. All limits are provisional until validated across varied styles.

| Gate | Measure and limit | Notes |
|---|---|---|
| `figure` | in frame; DWPose ankles ≥ 0.4; ankle-to-sole ≥ 0.5 of brief | Blocking |
| `items` | item mask share ≥ 0.25 of brief share | Blocking; use `--phrase ITEM=PHRASE` if missed |
| `style` | soft-shading share per quarter ≤ 2.0× style source, nearer to it than other sources | Blocking (`dino_bands` reported only) |
| `colours` | item median CIEDE2000 ≤ 10 vs `merged.palette` (outlines L\* < 18 omitted on light items) | Advisory |
| `hair` | at 1024 px height: hue IQR ≤ 1.5× source (floor 4°), tone peak ≥ 0.75× | Advisory; catches mottled/airbrushed hair |
| `proportions` | ≥ 3 item edges; median relative split-ratio diff ≤ 0.08 vs `item_rows` | Advisory |
| `accents` | off-palette chromatic share (ΔE ≥ 25) ≥ 0.4 of source (`accent_min` 0.005) | Advisory |
| `pose` / `hands` | elbows/wrists within 0.045 height; hand ΔE ≤ 10 and share ≥ 0.5 of source | Advisory |
| `face` | DINOv3 cosine of face crop to face role | Reported only |

`recolour` shifts failing items onto the brief's colour by one Lab offset inside each mask (keeping outlines L\* < 18 on light items) and writes masks plus a replayable processor `edit` step beside the output.

## Using a brief in `refset`

Pass `brief` to `refset` with `front_method: "generate"` (`input` = pose/outfit source, followed by other sources and optional `brief_crops`: `face`, `expression`, `style:hair`, ...). Set `brief_images: false` for prompt-only generation. If both `style` and `style_file` are omitted, the brief defaults to Klein. Set `engine: "qwenedit"` to use Qwen-Image-Edit. With `brief`, the front skeleton and `front_method: "arms_edit"` follow the brief's arm angles instead of 45° A-pose. `brief_hands: true` passes pose-source hand crops (off by default due to colour drift); on painted fronts, prefer selecting hands via the `hands` check over `hand_repair`.

Run `./art describe brief` for actions. Back to [REFERENCES.md](REFERENCES.md).
