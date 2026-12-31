# retexture

Paint a new texture on a GLB from a text, or repair one area of the texture it has. The shape stays as it is.

New texture: give input and prompt. Four side views are first generated as one picture, so they agree with each other. Then every side, top and bottom are generated again alone and larger, seven pictures in all. A picture that does not keep the outline is thrown away. Each view is laid back on the texture, the view that looks straight at a surface counts most. Across a joint between views, plain paint blends over 15% of the part width and fine marks over seven source pixels. Small gaps at a view edge borrow paint only from the same piece facing the same way. Small exposure differences fade into the base over at most 15% of the piece width. Hidden surfaces take the plain base colour of their material, estimated from visible paint after removing directional shading when the light can be fitted. Fully hidden materials keep a plain tone from the input. Set `inside_material` to an exact material name from the input GLB to cover the inward faces of a partly hidden cavity, including any visible stretch. If no cavity is identified, the material applies only to unseen texels.
Describe the main material and where each accent goes. Specify face and hair colours for a figure. Check them in preview.png because outline fit only checks shape. Paint cannot add transparency or refraction. Stripes or painted bands asked for in words break between views or spill onto neighbouring parts (2 of 3 models); place stripes by position with a mask or box repair instead. The finish in retexture.json applies everywhere except an explicit inside material.
Repair: add box, part or mask. A box is generated once, from its own side, and the change lands in its middle. If the box spans a gap or a change in depth, it shrinks onto the surface at its middle, and `box_used` in retexture.json says where, `width_reached` how wide it still is, with a warning. If the middle is empty or too narrow for the change, choose a smaller box on solid material. The drawing is made square to the surface with the surface laid flat, so a sticker is not stretched on a slope or a curve. A part is searched in all six views, which vote, and is generated from up to four sides. First run without a prompt to get preview.png, read the box off it, then run again with the box and an instruction. Only the chosen texels change; every other pixel of the texture is kept.
preview.png shows front, left, back in the first row and right, top, bottom in the second, 512 pixels each, without light. Left is the model's own left (+X); the front faces +Z.
Vertices, weights, morphs and animation keep their values. A model without usable UVs gets a new UV set (new_uvs in retexture.json says why), which splits vertices along the cuts. A new texture replaces the old metallic and roughness values and removes glow maps. The normal map stays. An inside material adds a separate finish in a packed metallic and roughness texture.
retexture.json: seen is the share of the texture a view painted, from_neighbours the share bridged at view edges, from_material the share filled with plain paint, outline_fit how well each drawn view kept the outline (1 is exact), used whether it gave paint, repaired the share of the area that was drawn, the rest took the new paint beside it, shared_texels the share used by more than one triangle.

## Example brief

```json
{"goal": "retexture", "input": "$model", "prompt": "a radio made of light oak wood with brass knobs and a cream cloth speaker grille"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe retexture --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required | Static or skinned GLB, up to 1.5 million triangles, not compressed. |
| `mask` | `image` | Optional | Repair: picture in the layout of the model's texture, white marks what may change. |
| `prompt` | `str` | `null` | New texture: what the object is and is made of ("a radio of light oak with brass knobs"). Repair: an instruction ("Remove the scratch"). Without it only preview.png is made. |
| `box` | `list` | `null` | Repair: area as [x0, y0, x1, y1] in pixels of preview.png, inside one of its six views. |
| `part` | `str` | `null` | Repair: area by name, for example "handle", found with SAM 3. |
| `size` | `int` · 256 to 4096 | `null` | New texture: side of the picture in pixels. Unset: as before, or 2048. |
| `metallic` | `num` · 0 to 1 | `null` | New texture: default value (unset: 0). |
| `roughness` | `num` · 0 to 1 | `null` | New texture: default value (unset: 0.7). |
| `inside_material` | `str` | `null` | For a new texture, give a material name from the input GLB to line a partly hidden cavity. Takes its plain base colour and its metallic and roughness factors. |
| `figure` | `bool` | `false` | New texture: true for a person or animal with limbs spread out. The sides are then painted from front and back, so no hanging arm is drawn on the hip. |
| `fill_bare` | `bool` | `true` | New texture: where one side alone still shows bare grey clay, paint it like its surroundings and generate that side again. false keeps a grey part that belongs on one side only, such as a steel plate. |

## Outputs

Primary file `retextured.glb` via `comfy+blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `retextured.glb` | `glb` | Yes |
| `preview.png` | `image` | Yes |
| `retexture.json` | `json` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `shape_unchanged` | Structural |
| `outside_unchanged` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |
| Nodes | `LoadImage`, `SaveImage`, `VAEDecode` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 13104 | 8192 | 100 | 190 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Look at preview.png at full size: joints between the sides, top and bottom, paint that slid over an edge, light or shadow painted into the texture. A view with used false in retexture.json gave no paint and its side is filled from the others: try another seed.

Use `./art describe retexture --full` for integrity overrides.

## Results

- A new texture takes about 3 minutes with the card to itself, a repair by box half a minute, and by part 3 to 4 minutes, peaking near 13 GB VRAM.

## Known issues

- On a person Klein often adds an extra arm or another pose. Use figure for that. Its sides are plainer, and joints between front and back colour can show on top of the arms and on the head.
- Without figure, a person with stretched arms gets a second hand painted on each hip.
- A repair across thin steep edges, such as the slats of a grille, leaves fine lines of the old colour there. The same can happen along the edge of a part, where it meets the next one.
- Visible paint can retain light and shadow from the generated views.
- Unseen surfaces get a plain colour. Patterns stop there. The inside test looks for recessed faces pointing back towards their own piece. Multiple hollows and deep folds can share a lining. The finish uses scalar factors even when the source has finish maps.
- Parts that share texture space, such as mirrored halves, get the same paint, and so does a mesh placed twice.
- Cut-out surfaces such as leaves on cards are painted as if they were solid.
- A box repair covers one of the six views. For a larger area run it once per view, or use part or mask.
- Stripes or painted bands asked for in words break between views or spill onto neighbouring parts (measured broken in 2 of 3 models). Place stripes by position with a mask or box repair instead.
