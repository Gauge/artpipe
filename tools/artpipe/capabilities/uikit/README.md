# uikit

Export interactive HUD widget states, nine-slice metadata, packed state atlas and scaled label-box previews.

Read when: generating nine-slice interface widget states, packed state atlases, scaled label-box previews or optical icon sizes on CPU.

## Usage

Supply a base `input` PNG and nine-slice `margins: [left, top, right, bottom]` leaving a positive center. Default synthesizes `normal`, `hover`, `pressed`, `focus` and `disabled` into `states/`, `atlas.png`/`atlas.json` (extruded when `padding > 0`), `uikit.json` and `preview.png`. Set `layout_only: true` for `panel.png` and nine-slice rectangles only (cannot combine with `max_overflow_ratio`).

```sh
./art plan '{"goal":"uikit","input":"input/panel.png","margins":[12,12,12,12],"label":"Confirm","max_overflow_ratio":1.0}' --save button-kit
./art doctor --job button-kit
```

- Use `resample: "nearest"` for pixel-art widgets, `scales` / `sizes` / `label_padding` for label fit previews (shrinks down to 10 logical px; Arabic shaping needs Pillow RAQM), and `optical_sizes` (with optional `optical_inputs`) for registered icon layers in `optical/` ([icon sizes](../../../../docs/artpipe/kinds/icon.md)).

## Review

Inspect state contrast, nine-slice corner preservation, focus ring clarity and label fit in preview.png at target scales.

Run `./art describe uikit --full` for fields, defaults, outputs and requirements.
