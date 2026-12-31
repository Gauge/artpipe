# layershadow

Turn cast shadows into their own layers (normal-blend RGBA with engine=joined_edit + plain_plate for movable shadows; Multiply for in-place removal) or remove them.

Inspect each movable shadow (engine=joined_edit with plain_plate) before use. This fails most on soft pale shadows, shadows crossing two grounds of different colour, touching neighbours, or incomplete cutouts.

A movable cast shadow is made in one way only: `engine=joined_edit` with `plain_plate`, when the caller asks for it. Pass a finished `layershadow` result in `layerise`'s `shadow_layers` to attach it beside a thing's resting Multiply shadow as `moved_only` (hidden at rest, shown when moved, so the resting picture stays exact).

Use `engine=joined_edit` with a whole removal edit in `clean_plate`, the caster finder row in `elements`, its ID (or list of IDs) as `removed_caster`, and its checked alpha in `caster_matte`. Everything that changed and hangs together with the caster passes into shared `draft_join` via `goes_too` (optional `goes_too` and `neighbours` masks or part names may also be passed). Regions named in `exclude_boxes`, `exclude_words` or `exclude_mask` are protected in `clean.png` and removed before shadow pieces are formed. For shadows, pass `plain_plate` (an edit keeping the caster and its cast shadow on one even pale ground) so shadow shape and softness come from the plain ground with zero ground-texture rules: the caster is cut out in `plain_plate` itself (`cutout.dual_matte` unless `plain_matte` is supplied), aligned onto `caster_matte` by shift and size, carried under the thing strictly inside its outline with a feathered hidden edge, and painted as one ordinary normal-blend RGBA layer (`(1 - a) * ground + a * colour`) fitted over the whole shadow at once. If a shadow touches a neighbour shadow and nothing is kept, `status` is `not done` (an empty layer is never called a result) and `touching_outline.png` outlines the joined piece so the caller can pass `exclude_boxes` or a precise `exclude_mask`. The result gives the retry instructions and the box coordinate origin. The plain-plate fit describes one cast with one global tint and peak opacity. It cannot separate overlapping lights or spatially varying shadow colours. Use `effect=glow` for emitted light or `effect=reflection` for a mirror image. These roles use their own measurements and ignore the plain shadow plate. Shadows touching the picture edge report `cut_sides`; pass `extend_shadow_px` to continue the flat shadow straight along its own direction with the same colour, opacity and width, or widen the source first with `repaint` `pad` and pass `picture` or `extend_pad`. Set `measure_only=true` with a saved `clean.png` (and optional `join_weight.png`) to re-run only measuring. Checks return advisory notes so the calling agent looks and chooses.

For in-place shadow removal or Multiply separation without removing the caster, `auto` (SAM 3), `cpu`, `support`, and `difference` remain available. What SAM 3 does not find is reported as not found. The grayscale `shadow_support.png` gives the accepted support independently of surface recovery. With `ground=auto` SDXL redraws the ground where the outline still shows clearly (`edge_left` from 3 on), and `ground=rebuild` stays on CPU. In-place shadow detection from the picture alone is unreliable on busy ground and with `cpu`; inspect `shadow_support.png`. Use `effect=reflection` with an aligned `clean_plate` or `effect=falling` (with `quarter_sam3` or quarter masks) for reflections and discrete falling particles.

Use `engine=repose_still` as the single-still option ('put it there, the picture is made new') when a thing moves across scene geometry (such as off a wall into open space): pass the newly generated still as `clean_plate`, `caster_matte`, and `moved_shift: [dx, dy]`. It publishes the still and records a placement note in `shadows.json` when the thing did not arrive at its target place, without refusing it.

### End-to-end example (`segment` to moved check picture)

Each stage is inspected before planning the next. Replace `<RUN_*>` with each finished run ID.

1. Find the caster, any held piece that moves with it, and touching neighbours (`segment` writes `parts.json` and `masks/`):
   `./art plan '{"steps":[{"id":"seg","kind":"segment","input":"scene.png","parts":{"caster":{"prompt":"the person"},"held_frame":{"prompt":"the wooden frame held in the hands"},"nb_left":{"prompt":"the nearby chair"},"nb_right":{"prompt":"the side table"}}}]}' --save sh_seg && ./art run sh_seg`
2. Make two whole-canvas edits (no `keep_unchanged`): `clean_plate` removing the thing and its cast shadow, and `plain_plate` keeping the thing and its cast shadow on one even pale featureless ground at the exact same scale and position:
   `./art plan '{"steps":[{"id":"clean","kind":"edit","engine":"klein","steps":4,"input":"scene.png","seed":101,"prompt":"Remove the person, the wooden frame in their hands, and their cast shadow completely, leaving only the continuous lit floor and background unchanged."},{"id":"plain","kind":"edit","engine":"klein","steps":4,"input":"scene.png","seed":102,"prompt":"Keep only the person, the wooden frame in their hands, and their cast shadow in the exact same size and position, replacing the entire background and floor with one even pale off-white featureless ground."}]}' --save sh_edits && ./art run sh_edits`
3. Cut out the caster directly from `segment`'s `parts.json` (pass one name in `element` or a list to union held parts without a script; writes `alpha/000_<name>.png`):
   `./art plan '{"steps":[{"id":"edge","kind":"layeredge","engine":"feynobg","input":"scene.png","elements":"output/artpipe/<RUN_SEG>/seg/parts.json","element":["caster","held_frame"]}]}' --save sh_edge && ./art run sh_edge`
4. Separate the normal-blend RGBA shadow layer (`engine=joined_edit` accepts `parts.json`, a list in `removed_caster`, and a list of part names or mask images in `neighbours`; other engines write Multiply layers):
   `./art plan '{"steps":[{"id":"sh","kind":"layershadow","engine":"joined_edit","input":"scene.png","elements":"output/artpipe/<RUN_SEG>/seg/parts.json","removed_caster":["caster","held_frame"],"neighbours":["nb_left","nb_right"],"caster_matte":"output/artpipe/<RUN_EDGE>/edge/alpha/000_caster.png","clean_plate":"output/artpipe/<RUN_EDITS>/clean/pass-01.png","plain_plate":"output/artpipe/<RUN_EDITS>/plain/pass-01.png"}]}' --save sh_sep && ./art run sh_sep`
5. Render a moved check picture (`composite.png`) by shifting the shadow and caster layers together with `compose` (`blend=normal` for `joined_edit` shadows):
   `./art plan '{"steps":[{"id":"moved","kind":"compose","layers":[{"image":"output/artpipe/<RUN_SEP>/sh/layers/000_ground.png"},{"image":"output/artpipe/<RUN_SEP>/sh/layers/001_shadow.png","x":180,"y":0,"blend":"normal"},{"image":"output/artpipe/<RUN_SEP>/sh/layers/002_caster.png","x":180,"y":0,"blend":"normal"}]}]}' --save sh_moved && ./art run sh_moved`

## Example brief

```json
{"goal": "layershadow", "input": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe layershadow --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | The picture. |
| `layerset` | `layerset` | Optional | Optional existing LayerSet. A flat receiver is used by default. |
| `elements` | `layerelements` or `json` | Optional | Optional caster masks or role=shadow rows (elements.json from layerfind/layeredge, or parts.json from segment). Shadow mask values are thresholded at 0.5 unless the row declares mask_kind=opacity. Shadow rows can carry caster and receiver IDs. |
| `clean_plate` | `image` | Optional | Aligned image without the effect. Required for reflection. Shadow separation with engine=difference uses it to find and remove casts. |
| `plain_plate` | `image` | Optional | Same-canvas edit keeping the caster and its cast shadow on one even pale featureless ground (used by engine=joined_edit for ground-free shadow shape and softness). |
| `plain_matte` | `image` | Optional | Optional grayscale cutout matte of the caster in plain_plate. When omitted, joined_edit cuts it out automatically on a tight crop using cutout.dual_matte. |
| `caster_matte` | `image` | Optional | Canvas-sized soft grayscale caster matte refined from the finder mask with a cutout model. |
| `proposal` | `image` | Optional | Optional aligned grayscale proposal. White marks likely cast, reflection or particles. |
| `goes_too` | `image` | Optional | Optional canvas-sized mask of attached shadow, glow or reflection passed to shared draft_join. |
| `exclude_mask` | `image` | Optional | Optional canvas-sized grayscale mask of regions excluded from the separated effect. |
| `join_weight` | `image` | Optional | Optional saved join_weight.png from an earlier joined_edit run for measure_only re-runs. |
| `quarter_tl` | `image` | Optional | SAM 3 mask for the enlarged top left quarter of a falling particle image. |
| `quarter_tr` | `image` | Optional | SAM 3 mask for the enlarged top right quarter of a falling particle image. |
| `quarter_bl` | `image` | Optional | SAM 3 mask for the enlarged bottom left quarter of a falling particle image. |
| `quarter_br` | `image` | Optional | SAM 3 mask for the enlarged bottom right quarter of a falling particle image. |
| `mode` | `str` · `"layer"`, `"remove"` | `"layer"` | layer retains the effects as separate layers (normal-blend RGBA for engine=joined_edit shadows and reflections, add for glow; Multiply for auto/cpu/sam3/support/difference). remove keeps the recovered receivers. |
| `engine` | `str` · `"auto"`, `"cpu"`, `"sam3"`, `"support"`, `"difference"`, `"joined_edit"`, `"repose_still"`, `"quarter_sam3"` | `"auto"` | joined_edit with plain_plate is the one way to make a movable cast shadow (and also separates glow or reflection from a bounded removal draft). auto and sam3 use SAM 3 for in-place Multiply removal; cpu measures darker ground; support uses supplied masks; difference measures the change in an aligned clean_plate. repose_still checks a single new still made with the thing already placed at moved_shift. quarter_sam3 detects discrete falling particles in enlarged quarters. |
| `moved_shift` | `list` | `null` | Target [dx, dy] shift in pixels for engine=repose_still placement check. |
| `crosses_receiver_edge` | `bool` | `false` | Set when the cast crosses a curb, wall or step. Keep its source shape and warn about large moves. |
| `effect` | `str` · `"shadow"`, `"reflection"`, `"glow"`, `"falling"` | `"shadow"` | shadow separates cast shadows (Multiply by default, normal-blend RGBA with engine=joined_edit). reflection separates a mirror image from its clean receiver (normal blend). glow separates additive light (add blend). falling separates particles as a front layer. |
| `effects` | `list` | `null` | Optional list of one or more effect roles on the same caster for engine=joined_edit (e.g. ["glow", "shadow"]). Measured once from the signed change against the emptied place. |
| `exclude_boxes` | `list` | `null` | Optional list of [x0, y0, x1, y1] pixel boxes excluded from the separated effect in engine=joined_edit. |
| `exclude_words` | `list` | `null` | Optional list of short phrases naming regions excluded from the separated effect in engine=joined_edit (segmented via SAM 3). |
| `measure_only` | `bool` | `false` | With engine=joined_edit, treat clean_plate as an already-joined empty ground (such as @prev/clean.png) and run only the effect measuring step. |
| `picture` | `list` | `null` | Optional [x0, y0, x1, y1] rectangle of the original picture inside a canvas widened with repaint pad. Original-size masks and elements are padded into it and tree.picture is recorded. |
| `extend_pad` | `list` | `null` | Optional [left, top, right, bottom] canvas extension used when an effect runs out of the picture. Uses repaint pad when widening an un-widened input, or sets tree.picture on an already-widened input. |
| `extend_prompt` | `str` | `null` | Optional prompt passed to repaint pad when extend_pad widens an un-widened input. |
| `extend_engine` | `str` | `null` | Optional engine passed to repaint pad when extend_pad widens an un-widened input. |
| `extend_shadow_px` | `int` | `0` | When a shadow is cut by the picture edge (cut_sides), carry the flat shadow straight past each cut side by this many pixels with the same colour, opacity and width (no drawing model needed). |
| `reflection_scope` | `str` · `"object"`, `"scene"` | `"object"` | For a scene-wide reflection, set scene to keep the existing receiver and report it as not separable. |
| `particle_phrases` | `list` | `null` | Discrete particle phrases for quarter_sam3. Defaults to falling leaf and falling petal. |
| `dense_precipitation` | `bool` | `false` | With effect=falling, report dense rain or snow as not done. |
| `shadow_move` | `str` · `"auto"`, `"stay"` | `"auto"` | Auto follows slides and usually holds a cast under a turning object. Stay holds it in place. Removing a caster drops its linked casts and reflections. |
| `ground` | `str` · `"auto"`, `"rebuild"`, `"redraw"` | `"auto"` | What lies under the shadow afterwards. rebuild (no model) brightens it and continues the lit ground where the outline shows; best on plain ground. redraw lets SDXL generate it again after that; it invents new ground, so joints and stones do not stay where they were. auto rebuilds, generates only if the outline still shows clearly (edge_left from 3 on) and keeps what shows less; without SDXL it rebuilds, and plan and result say so. |
| `shadows` | `str` · `"own"`, `"all"` | `"own"` | Which shadows to take out. own: those of the objects, which touch an object's foot or lie in the same direction from it; shade that belongs to the room or to something outside the picture stays. all: every cast shadow found. Shadows you pass in elements or proposal are always all taken. |
| `removed_caster` | `str\|list` | `null` | The part name (or list of part names unioned as one caster, e.g. ["caster", "held_frame"]) in elements removed along with its shadow or reflection in clean_plate. Works with elements.json from layerfind/layeredge or parts.json from segment. |
| `neighbours` | `str\|list` | `null` | Optional canvas-sized mask image, list of mask images, or list of part names in elements for nearby things that must stay exact in shared draft_join. |
| `clean_plate_origin` | `object` | `{}` | Generation provenance for the hidden paint offer from a reflection edit. Can include engine, model and seed. |
| `light_direction` | `list` | `null` | Optional image-space [dx, dy] pointing away from the light. |

## Outputs

Primary file `layerset.json` via `python+comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `layerset.json` | `layerset` | Yes |
| `tree.json` | `json` | Yes |
| `layers` | `directory` | Yes |
| `hidden_offers` | `directory` | Yes |
| `masks` | `directory` | Yes |
| `composite.png` | `image` | Yes |
| `shadows.json` | `json` | Yes |
| `clean.png` | `image` | Yes |
| `matched_draft.png` | `image` | Yes |
| `join_weight.png` | `image` | No |
| `plain_matte.png` | `image` | No |
| `touching_outline.png` | `image` | No |
| `shadow_support.png` | `image` | Yes |
| `supports` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 7500 | 8192 | 32 | 110 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 8 | sm_86 | No |

## Review

Move the figure layer: no dark copy of the shadow may stay baked into the background.

Use `./art describe layershadow --full` for integrity overrides.
