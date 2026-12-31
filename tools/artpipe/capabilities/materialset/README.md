# materialset

Generate procedural tileable PBR maps, architectural trim sheets or decal atlases with stated UV conventions, reusing tile and normalmap.

Inspect the assembled material in a repeating grid under the intended lighting.

Synthesizes coherent PBR map sets (`albedo`, `normal`, `height`, `roughness`, `metallic`, `ao`, and glTF packed `orm` with R=AO, G=Roughness, B=Metallic) on CPU using NumPy, reusing `visual.tile` for periodic boundary correction and `normalmap` for tangent-space normal derivation.

Supports full tileable `pbr` surfaces (procedural or from an optional `input` image), U-tileable horizontal `trim` sheets, and straight-RGBA `decal` atlases with edge color bleed. `uv_layout.json` states explicit `uv_origin`, wrap axes, normal Y convention, color spaces and per-region pixel/UV bounds.

For registered photometric capture, supply the first diffuse image as `input`, the remaining images in `views` and one direction toward each light in `lights` (+X right, +Y up, +Z toward camera). Use opaque, equal-power sRGB shots with identical exposure and camera. Use crossed shots as diffuse and optionally matching `parallel` shots for the peak positive linear difference in specular.png. This measures sampled highlights, not a BRDF or roughness. A zero-based `holdout` excludes one direction and saves its diffuse prediction and absolute linear residual as sRGB plus linear MAE. known.png excludes black, clipped and invalid training pixels. confidence.png measures fit, not calibration accuracy. Shadows, motion and interreflection bias the solve.

Use pbr mode. Measurements are resized to size and preserved without seam correction. Use tileable=false for non-repeating subjects. Height is relative integrated relief, AO and roughness are artistic derivatives.

Use `field` in pbr mode to drive both color and relief directly. See [field syntax](../../../../docs/artpipe/kinds/tile.md#periodic-fields).

Use `pack` to copy raw channels in output RGB(A) order, e.g. `["orm.b","!orm.g","normal.r",1]`. Prefix ! to invert (including normal.g for opposite Y), or use a constant 0..1. `pack_space` declares interpretation only. Use 8-bit sources. packed.png accepts albedo, normal, height, roughness, metallic, ao, orm and available capture outputs.

## Named sheet parts and layers

Use zero-based indices into `sources` (8-bit images). Lowercase IDs start with a letter. Share `texels_per_meter` across a kit for matching scale and optionally `palette` for exact final albedo colors. Pass `kit` as `@tileSet` or `@RUN:tileSet` to inherit both settings from a materialset instead of repeating them. UV regions record their size in metres.

- In trim or decal mode, `parts` replaces automatic layout. Each top-left [x,y,w,h] leaves room outside for padding. Trim spans full width with padding only above and below. Supply horizontally repeating artwork. Images scale to the rectangle with nearest sampling. Use straight RGBA decals. Optional normal and ORM are raw bytes in the declared convention. Otherwise use height for normals, AO = 1 and constant roughness (default range midpoint).
- For example, `{"mode":"trim","size":128,"padding":4,"sources":["@band"],"parts":[{"id":"edge","rect":[0,4,128,24],"albedo":0,"height":{"layers":[{"shape":"wave","repeat":[8,1]}]}}]}`. Recolor by using `"sources":["@sheet/parts/edge"]` and replacing the row with `{"id":"edge","rect":[0,4,128,24],"reuse":0,"albedo":"#165040"}`. Keep size and normal convention. Omit albedo to retain all maps. Add a row in unused space without moving other UVs.
- For a soft card use `{"mode":"decal","parts":[{"id":"beam","rect":[8,8,240,496],"albedo":"#fff5bf","bounds":[0.5,0.7,0,0.8],"feather":[0.1,0.4],"mask":{"layers":[{"shape":"noise","repeat":[10,2]}]}}]}`. Read straight RGBA at `@sheet/parts/beam/albedo`, coverage at `@sheet/parts/beam/alpha`. A mask multiplies albedo alpha. Set mask levels [black,white] (reverse to invert), normalized bounds [left,right] at top then bottom, and inward feather fractions [x,y]. Signed relief −1..1 displaces height around 0.5 by half the value times coverage. Mask and height accept grayscale indices or [scalar fields](../../../../docs/artpipe/kinds/tile.md#periodic-fields) without stops or input.
- For terrain use `{"sources":["@land/masks/base","@soil/albedo","@land/masks/ledge","@stone/albedo"],"layers":[{"id":"base","mask":0,"albedo":1},{"id":"ledge","mask":2,"albedo":3}]}` in pbr mode. Each opaque tile repeats at one input pixel per output texel. Supply matching normal, height and ORM indices for relief. Omitted maps use flat defaults. Masks must match each other and cover the output. They resize bilinearly and normalize before linear-light color, normalized vector and linear data blending. Set tileable=false for non-periodic masks or partial repeats.
- `layers/ID/` retains each source tile and mask as PNG. For a swap, reference the prior run's masks and unchanged tiles plus one new source in a fresh blend. No erosion or tile generation runs during a blend.

## Example brief

```json
{"goal": "materialset", "mode": "pbr", "size": 512, "pattern": "bricks", "scale": 4, "normal_convention": "opengl", "uv_origin": "bottom-left"}
```

## Options

See `./art describe materialset --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Optional | Optional source albedo image; tiled via visual.tile in pbr mode or sampled into strips/decals. |
| `views` | list of `image` | Optional | Registered diffuse images after input. |
| `parallel` | list of `image` | Optional | Matching parallel-polarized exposures including the first. |
| `kit` | `materialset` | Optional | Prior materialset.json supplying texels_per_meter and any exact palette. Cannot be combined with palette, texels_per_meter or lights. |
| `sources` | list of `image` or `directory` | Optional | Images for parts or layers, or a prior parts/ID directory for reuse. Requires parts or layers; every entry must be referenced by zero-based index. |
| `mode` | `str` · `"pbr"`, `"trim"`, `"decal"` | `"pbr"` | Sheet layout: tileable PBR texture, horizontal trim sheet, or alpha-masked decal atlas. |
| `size` | `int` · 64 to 2048 | `512` | Square output texture width and height in pixels. |
| `pattern` | `str` · `"noise"`, `"bricks"`, `"tiles"`, `"planks"`, `"hex"`, `"voronoi"`, `"stripes"` | `"bricks"` | Procedural surface for pbr mode without input, field or layers. trim and decal have their own strips and shapes; use parts for your own. |
| `scale` | `int` · 1 to 32 | `4` | Integer repeat frequency across the tile. |
| `base_color` | `str` | `"#8c857b"` | Primary sRGB #rrggbb surface color. |
| `accent_color` | `str` | `"#4a4642"` | Secondary sRGB #rrggbb mortar, bevel or decal color. |
| `roughness_range` | `list` | `[0.45, 0.85]` | Linear [min, max] roughness range in [0, 1] with min <= max across surface relief. |
| `metallic` | `num` · 0.0 to 1.0 | `0.0` | Base linear metallic factor. |
| `normal_strength` | `num` · 0.0 to 16.0 | `2.5` | Relief strength passed to normalmap.height_to_normals. |
| `normal_convention` | `str` · `"opengl"`, `"directx"` | `"opengl"` | Tangent-space normal map Y axis convention. |
| `uv_origin` | `str` · `"bottom-left"`, `"top-left"` | `"bottom-left"` | UV origin for uv_layout.json (bottom-left for glTF/OpenGL, top-left for DirectX/image space). |
| `texels_per_meter` | `num` · 16.0 to 8192.0 | `512.0` | Declared texel density in pixels per metre. |
| `tileable` | `bool` | `true` | Apply visual.tile periodic boundary correction in pbr mode and wrap normal/AO kernels. |
| `strip_count` | `int` · 2 to 16 | `4` | Number of horizontal strips in trim mode. |
| `decal_count` | `int` · 1 to 36 | `6` | Number of packed decals in decal mode. |
| `padding` | `int` · 0 to 64 | `8` | Bleed/padding margin in pixels around trim strips or decal cells. |
| `max_seam_delta` | `num` · 0.0 to 1.0 | `null` | Optional acceptance threshold for the mean seam jump over the wrapped border in [0, 1]. In a generated pattern only what exceeds its own largest step counts. |
| `lights` | `list` | `null` | At least three nonzero [x,y,z] directions (one per diffuse shot, including input) in pbr mode without field, kit or palette. |
| `holdout` | `int` · at least 0 | `null` | Excluded relighting index from zero (requires at least four views). Writes relit.png and residual.png. |
| `field` | `object` | `null` | Exact layers with shape, repeat, offset, amount, radius, op and optional gradient stops (pbr mode only). See docs/artpipe/kinds/tile.md#periodic-fields. |
| `pack` | `list` | `null` | Three or four RGB/RGBA channel selectors or constants 0..1. Writes packed.png. |
| `pack_space` | `str` · `"linear"`, `"srgb"` | `"linear"` | Interpretation of copied channels. |
| `parts` | `list` | `null` | Named trim or decal rectangles (at least 3x3, non-overlapping with padding), with independent maps, optional soft mask or reuse index. Cannot be combined with input, field, layers, strip_count or decal_count. |
| `layers` | `list` | `null` | Named pbr tiles under full-size masks. Index sources by albedo, mask and optional normal, height, orm. Cannot be combined with input, field or parts. |
| `palette` | `list` | `null` | Snap albedo RGB to the nearest of 1..256 #rrggbb colors in Oklab, preserving alpha and data maps. Cannot be combined with kit or lights. |

## Outputs

Primary file `materialset.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `materialset.json` | `materialset` | Yes |
| `albedo.png` | `image` | Yes |
| `normal.png` | `image` | Yes |
| `height.png` | `image` | Yes |
| `roughness.png` | `image` | Yes |
| `metallic.png` | `image` | Yes |
| `ao.png` | `image` | Yes |
| `orm.png` | `image` | Yes |
| `uv_layout.json` | `uv_layout` | Yes |
| `preview.png` | `image` | No |

## Checks

| Check | Requirement |
| --- | --- |
| `maps_aligned` | Structural |
| `uv_valid` | Structural |
| `seam_delta` | <= `max_seam_delta` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `cv2` |
| Solid | No |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 4 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect preview.png for 2x2 repeat seams (pbr), horizontal wrap and strip bevel alignment (trim), or alpha halo and padding clearance (decal), plus normal/ORM consistency.

Use `./art describe materialset --full` for integrity overrides.

## Known issues

- Procedural surfaces are calculated without a model and can look synthetic; inspect preview.png before use.
- Clipped bright areas in photometric capture stay unknown and must be masked out.
