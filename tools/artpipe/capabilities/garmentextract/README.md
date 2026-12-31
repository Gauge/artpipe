# garmentextract

Cut named clothing from dressed and take-off shapes, line the pieces and review them on the mannequin.

Results vary from one input to the next. Look at each one before you use it.

Marks JSON contains camera with image_size [width, height], distance_m, height_m, middle_row and views by angle (000 front, 090 own left). Each view gives turn, tilt_down_degrees, focal_pixels and axis_column. Set pieces to a map keyed by final node name. Each piece has source=dressed or under, masks by angle and optional unknown masks for occluders. A missing angle gives no vote. Supply one-channel PNGs next to the marks JSON. Optional layer integers set take-off order. An optional seams list takes center and outward in XYZ and overlap_mm, inset, curve_mm, flatten or search_mm. For a measured waist strap, use band with height_m, width_mm and optional buckle. Supply a 4×4 under-to-dressed align matrix if already aligned. Use under_is_dummy=true for the final pair so the accepted body supplies the dummy.

## Example brief

```json
{"goal": "garmentextract", "dressed": "$dressed", "under": "$under", "body": "$body", "marks": "$marks"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe garmentextract --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `dressed` | `glb` | Required | Dressed exterior in metres, +Y up and +Z front. |
| `under` | `glb` | Required | Next take-off shape in the same pose. |
| `body` | `glb` | Required | Accepted body GLB with one mesh or a node named Dummy. |
| `marks` | `json` | Required | Calibrated views and named PNG masks relative to this JSON. |
| `dressed_paint` | `glb` | Optional | Optional painted version of the dressed shape. |
| `under_paint` | `glb` | Optional | Optional painted version of the take-off shape. |
| `thickness` | `num` · 1 to 12 | `5` | Lining thickness in mm. |
| `terrace` | `num` · 0 to 1.5 | `1.5` | Maximum terrace smoothing displacement in mm. |

## Outputs

Primary file `pieces.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `pieces.glb` | `glb` | Yes |
| `review.png` | `image` | Yes |
| `fit.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `trimesh` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Check seams and overlap in review.png. fit.json reports alignment residuals, inferred surface fraction, unlabelled shell candidates and any refused pieces. Watertightness is a topology check; inspect the fit before use.

Use `./art describe garmentextract --full` for integrity overrides.
