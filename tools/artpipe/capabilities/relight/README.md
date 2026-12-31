# relight

Apply new lighting to a picture or layer stack and write separate shading, shadow and highlight layers.

Relighting can be weak or inconsistent when the step estimates the maps.

An almost black picture is brightened first, and the result says so; a black one is left as it is, with a warning. relit = albedo x shading x shadow + highlight per layer, in stored sRGB values, so shading and shadow are Multiply layers and highlight is an Add layer in any paint tool. stack/layerset.json holds that stack; pass it to layerexport for a PSD. Shapes and alpha never change, so results of the same input under different lights can be crossfaded. Lights that make a surface brighter than its albedo put the excess in highlight. Depth is estimated on the GPU (Depth Anything V2 Small, Apache-2.0) when shape is auto and the picture is opaque, or shape is depth, and no depth is given; everything else runs on the CPU. With engine redraw, relit.png is the model's picture and computed.png the computed result; shading, shadow, highlight, layers and the stack still belong to computed.png. The model is told only the side, the colour and the strength of the lights, so position, softness and the other fine settings act through the computed result alone. relight.json gives same_detail, lost, moved_px and burnt (the share that glare turned white) under redraw, and the result warns when more than the light changed. With an estimated depth, light and shadow follow the edges of the picture, the turn from light to shade is soft, cast shadows fade with their length, and a blank paper margin stays flat. A light from behind (negative z) draws a lit rim on a cut-out figure, on the side turned to it, and leaves the rest in the ambient light; set ambient for the front. A whole picture has no such edge and only gets dim, and the result says so: cut the figure out first. The old picture's cast shadows are dropped when they are separate layers and stay when they are painted in: run layerise first to separate them. Sky, sun, text, paper backdrops and own-light layers neither cast nor catch shadows unless no_cast or no_catch say otherwise; shadows on a blurred backdrop are soft.

## Example brief

```json
{"goal": "relight", "input": "$picture", "lights": [{"direction": [-0.6, 0.5, 0.6], "colour": "#ffd9a0", "intensity": 0.8}], "ambient": [0.15, 0.18, 0.3]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe relight --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` or `layerset` or `json` or `directory` | Required | A picture (RGB or RGBA), a layerset.json, or a flat-lit folder's flatlit.json. |
| `albedo` | `image` | Optional | Flat-colour picture of the input. Unset: light_split estimates it. Use albedo_source when the art is already flat. |
| `normal` | `image` | Optional | Normal map of the whole picture, OpenGL (+Y up). |
| `depth` | `image` | Optional | Depth map of the whole picture, larger = nearer. |
| `guide` | `image` | Optional | A picture of the wanted light, for example from edit. Its smooth light per layer replaces the lights' diffuse part; every edge still comes from the albedo. |
| `emissive_masks` | list of `image` | Optional | Read from emissive[].mask; do not set it. |
| `unlit_masks` | list of `image` | Optional | Read from unlit[].mask; do not set it. |
| `engine` | `str` · `"computed"`, `"redraw"` | `"computed"` | Take redraw for whole pictures and a new mood such as evening light; computed for cut-outs, exact detail and machines without a large card. computed works the light out and keeps every line of the picture; in a whole picture its shape is only estimated, so the side of the light shows weakly. redraw lets FLUX.2 Klein generate the new light, led by the picture and the computed result: strong light and real cast shadows, but fine detail and colours can change a little and glare can hide things; relight.json says how much. A dark room can become bright without a warning, so look at the brightness. Another seed gives another picture. It costs about 65 s, 7.7 GB on the card and 15 GB of memory for 1024 x 1024 on an 8 GB card; computed takes about 35 s and 1.5 GB. |
| `edit_engine` | `str` · `"klein"`, `"qwenedit"` | `"klein"` | Edit model used when engine=redraw (default klein). |
| `steps` | `int` · 1 to 200 | `null` | Sampling steps override when engine=redraw. |
| `sampler` | `str` | `null` | ComfyUI sampler override when engine=redraw. |
| `scheduler` | `str` | `null` | ComfyUI scheduler override when engine=redraw. |
| `cfg` | `num` · 0.1 to 30 | `null` | CFG override when engine=redraw. |
| `lights` | `list` | `null` | Lights to use. direction [x, y, z] toward the light (x right, y up, z toward the viewer), or position [x, y, z] in pixels (top-left origin, z toward the viewer) with radius (px at half strength). colour #rrggbb or linear RGB, intensity, specular, shininess, shadow (true, false or 0..1), softness, bands (stepped cel light; 0 is smooth), layers (names it reaches). |
| `ambient` | `list` | `null` | Light from everywhere, linear [r, g, b]; 1 shows the full albedo. Unset: 0. |
| `emissive` | `list` | `null` | Glowing areas: mask file or layer name, colour (unset: the picture's own colours), intensity, glow (halo radius px), glow_strength, light (how strongly it lights its surroundings) and light_radius (px). |
| `unlit` | `list` | `null` | Areas that keep their own colours whatever the lights do, such as a sky, a screen or a sign: mask file, layer name, or area "distance" (the far end of a scene, found by depth), with intensity (default 1) to dim or brighten them. unlit.png shows the areas used. |
| `no_cast` | `list` | `null` | Layer names that cast no shadow. Unset: sky, sun, moon and text (by name), paper backdrops and layers named in emissive or unlit. [] lets every layer cast. |
| `no_catch` | `list` | `null` | Layer names that catch no cast shadow. Unset: the same layers as no_cast. [] lets every layer catch. |
| `soft_backdrops` | `num` · 0 to 2 | `0.6` | Extra penumbra for shadows on a blurred backdrop (fine detail well below the layers in front, as a far wall in a photo), which are also lighter; 0 turns it off. relight.json lists the backdrops and how soft. |
| `shape` | `str` · `"auto"`, `"bevel"`, `"depth"`, `"flat"` | `"auto"` | Where normals come from: auto (rounded silhouettes for cutouts, estimated depth for opaque pictures), bevel, depth or flat. |
| `albedo_source` | `bool` | `false` | The input is already flat colour: use it as the albedo as it is. |
| `relief` | `num` · 0 to 4 | `0.35` | How far depth 0..1 reaches, as a share of the canvas diagonal. Sets how long cast shadows are. |
| `detail` | `num` · 0 to 1 | `1.0` | How much of the painted occlusion and creases in the source shading to keep. |
| `source_highlight` | `num` · 0 to 1 | `0.0` | How much of the source's own highlights to keep. |

## Outputs

Primary file `relit.png` via `python+comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `relit.png` | `image` | Yes |
| `shading.png` | `image` | Yes |
| `shadow.png` | `image` | Yes |
| `highlight.png` | `image` | Yes |
| `unlit.png` | `image` | Yes |
| `relight.json` | `json` | Yes |
| `stack/layerset.json` | `layerset` | Yes |
| `stack` | `directory` | Yes |
| `layers` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 1500 | 4096 | 64 | 35 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Compare relit.png with the input: shapes and edges must match, shadows must fall away from the light, and nothing should look tinted instead of lit.

Use `./art describe relight --full` for integrity overrides.
