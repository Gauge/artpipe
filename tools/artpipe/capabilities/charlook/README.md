# charlook

Paint named GLB materials, add toon depth parts, pack drawn face parts and bind expression tiles and morph targets.

Use a self-contained GLB with unique material names. To edit meshparts output, pass @parts for a step named parts and use its material names. Static surfaces support look edits. VRM export needs a rigged humanoid. Painted parts need TEXCOORD_0 and separate UVs in [0,1] per atlas material. Use uncompressed triangles.
Build named shapes first with rig.morph_targets (skeleton=existing for a rest skin). Use charfit.transfer_morphs on fitted parts, then charlook. faceanim can drive the same names on @look using WAV cues. Its clips drive morphs only.
For materials, base and shade accept a #RRGGBB color or an images index. Omit base to keep an embedded UV0 texture and its factor. Supply base explicitly to replace vertex colors. Shade defaults to base.
Use ramp_softness from 0 (hard) to 1 (broad), texture_detail from 0 (average) to 1 (original) and normal_smoothing from 0 (source) to 1 (smoothed across coincident corners within each primitive).
Supply grayscale specular_mask, rim_mask, outline_mask and face_shadow by image index. White applies the full effect. Rim uses sRGB and the other masks use linear values. Set specular and shadow_strength in [0,1], rim_color and outline_color in sRGB, and outline_width in metres.
MToon uses the shadow map as a negative shading shift. Its outline color is constant per material. Specular uses KHR_materials_specular on the PBR fallback because MToon has no independent specular mask.
For each atlas use equal-size RGBA tiles from layers or edit. Supply a dedicated material per independent part. Drawing UVs use KHR_texture_transform with a padded horizontal strip. Apply one tile expression per material at a time.
Expression morphs address every matching target on active nodes by name. Standard VRM names such as aa, blink and happy go into preset. Other names go into custom.
To edit, feed look.glb back with only changed settings, tiles or expressions. For example use {"expressions":{"raise":{"morphs":{"Brow":0.7}}}}. Existing named expressions are replaced as a unit. Set replace=true with base to swap a material for an opaque surface, keeping the slot, sidedness, extras and geometry. Edits append data. Rebuild from source for a compact file.
Reuse changed PNGs by name, for example @look/parts/material-Face/base.png or @look/parts/material-Eyes/tile-open.png.
look.json lists material IDs, PNGs, normal accessors, UV regions, names and VRM binds. Supply vrm with the same rights and humanoid mapping as glbpack to also write look.vrm.
For review use {"preview":{"target":"Face","size":512,"views":[{"yaw":0},{"yaw":45,"expression":"blink"}]}}. The Blender approximation uses a fixed key light unless a view sets light, and ignores external shader graphs. Only the assets ship.
See [MToon](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_materials_mtoon-1.0/README.md) and [VRM expressions](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/expressions.md) for the interchange fields.
Depth options per material, each independent. Coordinates are the mesh data with +Y up and the face toward +Z, as in VRM 1.0. Parts of one rig share them.
normal_proxy in [0,1] replaces stored normals with those of an ellipsoid fitted to the material, or of proxies[proxy_mesh] (a GLB in the same coordinates). nose_shadow and cheek_shadow in [0,1] keep source normals where geometry protrudes at the nose or on the lower sides of the face. A grayscale normal_mask (white keeps source normals) adds any other region. Normal edits rebuild from the author's normals, so they combine with normal_smoothing and 0 restores them. Resupply proxies to edit normals built from a proxy mesh.
threshold_map is bake, an images index or none. It is a texture part: R is for light from +X and G for light from -X, and a texel is lit while its value exceeds the light's horizontal angle from the front divided by 180 degrees. Baking reads the current stored normals, so bake again after normal edits. MToon cannot read it: using it needs a project shader. The shader-free default is shade_shift in [-1,1] (MToon shadingShiftFactor) with ramp_softness (shadingToonyFactor = 1 - ramp_softness).
hull_width in metres adds a separate inverted-hull part: an unlit material named "<material> outline", one hull mesh per source mesh and one sibling node per source node, flipped and pushed out along the author's welded normals by hull_width times COLOR_0. COLOR_0 comes from outline_mask. It shares the skin, joints, weights and morph position deltas, so expressions move it. hull_width 0 detaches the node and a later width reattaches it. Hull triangles that face back into the material's own surface, such as mouth bags, nostrils, inner ear folds and closed slits, are left out, so wide hulls draw no hooks there. hull_creases false keeps them. MToon outline_width and outline_color stay a separate option.
shade_tint #RRGGBB multiplies the base texture or base color to make the MToon shade, for any material, including props and foliage. shade and shade_tint replace each other.
palette is an images index of a design view, with palette_box [x0,y0,x1,y1] in fractions to pick one material. It records clustered colors and reads the design's shading as a linear shade ratio and a highlight gain, then applies them to the material's own base, so a base texture keeps its detail in shade. Shade stays at most 0.45 of the lit luminance and at least 0.12 darker in OKLab lightness, so soft designs and dark hair keep a readable terminator. Then shade, rim_color and outline_color accept palette, and matcap and ramp accept palette, an images index or none. matcap writes MToon matcapTexture (additive). ramp is a 256 x 8 texture part, shade on the left and lit on the right, for project shaders. Explicit colors replace a derived one. A new palette or base refreshes every derived value. An outline color edit changes only the hull material.
hair_shadow {casters, elevation, softness, drop, strength} bakes a mask where the named caster materials, lowered by drop metres, block a light above the front at elevation degrees. Casters up to 2 cm behind the skin count, so caps that cut into the face still cast. It is combined with face_shadow into MToon shadingShiftTexture with scale -2. casters [] removes it. bake_size (default 1024) sets baked map sizes. Where UV islands overlap, the frontmost surface wins.
Depth parts are listed in look.json under controls, maps and hulls and in material extras.artpipeDepth (thresholdTexture, shadeRampTexture, hairShadowTexture). Preview views accept light [yaw, elevation] in degrees, and preview threshold=true approximates a project shader that reads the threshold map.

## Example brief

```json
{"goal": "charlook", "input": "$rig", "images": ["$open", "$closed"], "materials": {"Face": {"shade": "#bd826a", "ramp_softness": 0.35, "normal_smoothing": 0.6}}, "atlases": {"Eyes": [{"name": "open", "image": 0}, {"name": "closed", "image": 1}]}, "expressions": {"blink": {"tiles": {"Eyes": "closed"}, "morphs": {"Blink": 1}}}}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe charlook --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` or `vrm` | Required | Static or rigged GLB or VRM 1.0 from meshparts, charfit, a base character or a previous charlook edit. VRM export requires a humanoid skin. |
| `images` | list of `image` | Optional | Textures and equal-sized drawings within each atlas. Refer to this list by zero-based index. |
| `proxies` | list of `glb` | Optional | Optional proxy shapes for normal_proxy. Uses the same coordinates as the edited mesh. Refer to this list by zero-based index with proxy_mesh. |
| `materials` | `object` | `{}` | Patch surface and depth controls by unique material name. Colors use #RRGGBB in sRGB or palette. Maps use image indices. |
| `atlases` | `object` | `{}` | Dedicated material name to a list of named image tiles. First tile is rest. Matching names replace existing tiles. |
| `expressions` | `object` | `{}` | Expression name to morph weights and/or named atlas tiles. Tile changes are binary. |
| `vrm` | `object` | `null` | Export a VRM 1.0 rest avatar with explicit name, authors, licenseUrl and optional bone names. |
| `preview` | `object` | `null` | CPU Blender review PNGs. Frame a named material with target, or use the whole mesh. Yaw in degrees from +Z. |

## Outputs

Primary file `look.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `look.glb` | `glb` | Yes |
| `look.json` | `json` | Yes |
| `parts` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1536 | 64 | 8 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect lids, mouth closure, shadow boundaries and outline gaps at several angles. Check named tiles against morph extremes. Orbit the head under several key lights to check proxy normals, hair shadow bands and hull gaps.

Use `./art describe charlook --full` for integrity overrides.

## Known issues

- Projected textures stretch under the jaw and along the neck.
- Flat design views without a painted shade tone fall back to neutral darkening; set shade or shade_tint explicitly for flat styles.
