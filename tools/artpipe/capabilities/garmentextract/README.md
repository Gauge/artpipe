# garmentextract

Cut named clothing from dressed and take-off shapes, line the pieces and review them on the mannequin.

Results vary from one input to the next. Look at each one before you use it.

Read when: cutting named garments from dressed and take-off 3D meshes, adding inner lining, and reviewing them on the body (`pieces.glb`, `review.png`, `fit.json`).

## Extract and line garments

Pass `dressed` (exterior GLB in metres, `+Y` up, `+Z` front), `under` (next take-off mesh in the same pose), `body` (accepted body GLB with one mesh or a `Dummy` node), and `marks` (calibrated JSON with sibling single-channel PNG masks). Optionally pass `dressed_paint`, `under_paint`, `thickness` (`1..12` mm, default `5`), and `terrace` (`0..1.5` mm, default `1.5`).

```sh
./art plan '{"steps":[{"id":"ext","kind":"garmentextract","dressed":"input/dressed.glb","under":"input/under.glb","body":"input/body.glb","marks":"input/marks.json","thickness":5,"terrace":1.5}]}' --save extract-garment
```

- `marks` JSON defines `camera` (`image_size`, `distance_m`, `height_m`, `middle_row`, `views` by angle `000`/`090`...) and `pieces` keyed by final node name (`source`: `dressed` or `under`, per-angle `masks`, optional `unknown` occluder masks, `layer` order).
- Optional fields: `seams` (`center`, `outward`, `overlap_mm`, `inset`, `curve_mm`, `flatten`, `search_mm`), `band` (`height_m`, `width_mm`, `buckle`), 4×4 `align` matrix, and `under_is_dummy: true` on the innermost pair.

## Review

Check seams and overlap in review.png. fit.json reports alignment residuals, inferred surface fraction, unlabelled shell candidates and any refused pieces. Watertightness is a topology check; inspect the fit before use.

Run `./art describe garmentextract --full` for fields, defaults, outputs and requirements.
