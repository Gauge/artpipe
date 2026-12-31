# layershadow

Turn cast shadows into their own layers (normal-blend RGBA with engine=joined_edit + plain_plate for movable shadows; Multiply for in-place removal) or remove them.

Inspect each movable shadow (engine=joined_edit with plain_plate) before use. This fails most on soft pale shadows, shadows crossing two grounds of different colour, touching neighbours, or incomplete cutouts.

Read when: separating cast shadows, reflections, glow or falling particles into their own layers or removing shadows from a background.

## Movable cast shadows (`engine: "joined_edit"`)

Movable normal-blend RGBA cast shadows require `engine: "joined_edit"` with `clean_plate` (whole-canvas removal of the caster and shadow), `plain_plate` (whole-canvas edit keeping the caster and cast shadow on one even pale featureless ground), `elements` (`elements.json` or `segment`'s `parts.json`), `removed_caster` (ID or list of IDs), and `caster_matte` (refined alpha from [layeredge](../layeredge/README.md)). Pass a finished result to [layerise](../layerise/README.md) in `shadow_layers` to attach it as `moved_only: true` beside the resting Multiply shadow.

Inspect each stage before planning the next, replacing `<RUN_*>` with each finished run ID:

```sh
# 1. Segment caster, held piece and touching neighbours
./art plan '{"steps":[{"id":"seg","kind":"segment","input":"input/scene.png","parts":{"caster":{"prompt":"the person"},"held_frame":{"prompt":"the wooden frame held in the hands"},"nb_left":{"prompt":"the nearby chair"}}}]}' --save sh_seg
# 2. Generate whole-canvas clean_plate and plain_plate (without keep_unchanged)
./art plan '{"steps":[{"id":"clean","kind":"edit","engine":"klein","steps":4,"input":"input/scene.png","seed":101,"prompt":"Remove the person, the wooden frame in their hands, and their cast shadow completely, leaving only the continuous lit floor and background unchanged."},{"id":"plain","kind":"edit","engine":"klein","steps":4,"input":"input/scene.png","seed":102,"prompt":"Keep only the person, the wooden frame in their hands, and their cast shadow in the exact same size and position, replacing the entire background and floor with one even pale off-white featureless ground."}]}' --save sh_edits
# 3. Cut out caster + held piece directly from parts.json
./art plan '{"steps":[{"id":"edge","kind":"layeredge","engine":"feynobg","input":"input/scene.png","elements":"output/artpipe/<RUN_SEG>/seg/parts.json","element":["caster","held_frame"]}]}' --save sh_edge
# 4. Separate normal-blend RGBA shadow layer
./art plan '{"steps":[{"id":"sh","kind":"layershadow","engine":"joined_edit","input":"input/scene.png","elements":"output/artpipe/<RUN_SEG>/seg/parts.json","removed_caster":["caster","held_frame"],"neighbours":["nb_left"],"caster_matte":"output/artpipe/<RUN_EDGE>/edge/alpha/000_caster.png","clean_plate":"output/artpipe/<RUN_EDITS>/clean/pass-01.png","plain_plate":"output/artpipe/<RUN_EDITS>/plain/pass-01.png"}]}' --save sh_sep
# 5. Shift shadow and caster together with compose (blend=normal) to inspect
./art plan '{"steps":[{"id":"moved","kind":"compose","layers":[{"image":"output/artpipe/<RUN_SEP>/sh/layers/000_ground.png"},{"image":"output/artpipe/<RUN_SEP>/sh/layers/001_shadow.png","x":180,"y":0,"blend":"normal"},{"image":"output/artpipe/<RUN_SEP>/sh/layers/002_caster.png","x":180,"y":0,"blend":"normal"}]}]}' --save sh_moved
```

- **Exclusions and retries:** Pass `neighbours` (masks or part names) to protect nearby objects, and `exclude_boxes`, `exclude_words` or `exclude_mask` to keep regions out of the shadow. If a shadow merges with a neighbour and nothing is kept, `status` is `not done` and `touching_outline.png` marks the combined piece for exclusion. Set `measure_only: true` with a saved `clean.png` (and optional `join_weight.png`) to re-measure without re-joining.
- **Edges and limits:** The plain-plate fit uses one global tint and peak opacity and cannot separate overlapping lights or multi-colour casts. If `shadows.json` reports `cut_sides`, pass `extend_shadow_px` to extend a flat cut shadow, or widen the canvas with `repaint` `pad` and pass `picture` or `extend_pad`. `joined_edit` cannot be combined with `layerset` or `mode: "remove"`.

## Other effects and in-place engines

- **Glow and reflection:** Use `effect: "glow"` (requires `joined_edit`, additive blend) or `effect: "reflection"` (requires `clean_plate`, normal blend; set `reflection_scope: "scene"` to mark scene-wide reflections as not separable). Both ignore `plain_plate`. Use `effects` (for example `["glow","shadow"]`) to separate multiple effects on one caster.
- **Falling particles:** Use `effect: "falling"` with `engine: "quarter_sam3"` (or all four `quarter_*` masks); set `dense_precipitation: true` to mark dense rain or snow as not done.
- **In-place Multiply shadows:** Use `auto` (SAM 3), `sam3`, `cpu`, `support`, or `difference` (requires `clean_plate`) with `mode: "layer"` or `"remove"`. Inspect `shadow_support.png`; detection from the picture alone is unreliable on busy ground and with `cpu`. `ground: "rebuild"` stays on the processor, while `ground: "auto"` uses SDXL when an outline remains (`edge_left >= 3`) and `ground: "redraw"` always regenerates the ground (rejected with `clean_plate`).
- **Reposed still:** Use `engine: "repose_still"` with a generated still in `clean_plate`, `caster_matte`, and `moved_shift: [dx, dy]` when moving across scene geometry; check placement notes in `shadows.json`.

## Review

Move the figure layer: no dark copy of the shadow may stay baked into the background.

Run `./art describe layershadow --full` for fields, defaults, outputs and requirements.
