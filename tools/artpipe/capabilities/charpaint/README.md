# charpaint

Transfer colours and facial features from four character drawings to a textured GLB or named solids on the CPU.

For one thin textured relief with a plain back, set head=off and give only front and left. The rear takes one median colour from the visible edge. Supply all four views for a decorated back or depth over 35% of the smaller front dimension.
Use four matching transparent cutouts, with the head centred over the feet. For a separate head use head=only and four close-ups. Use body=keep for a body that already has painted highlights, such as leather or metal. This step makes no new drawings.
For a finished head use head=keep with body_node for a separate solid or head_from for a shared texture. For example, 0.8 preserves the top fifth.
For removable clothes or armour give each solid a unique node name and one triangle primitive. Use piece_colours to set the colour beneath each layer, for example {"Shirt":"#f8f8f0"}. Use head=off for helmets. Match the drawings to the assembled figure. Paint each layer in place before hiding or removing any piece. Up to three million triangles are supported.
At a hidden edge the nearest visible patches of that solid supply a soft transition. An explicit main colour fills deeper areas. Without a hint the colour follows the nearest visible surface on that solid. A completely covered solid without a hint uses its material colour and reports a warning. For hidden patterns give reference in the same pose, units and coordinates with painted UVs. Matching positions and normals identify the material, and visible drawings of that piece supply its colour. See pieces in paint.json for coverage and guided_texels.
Existing UVs need separate islands inside the unit square and embedded textures up to 2432 pixels per side on assemblies and 2048 on a single textured surface. Blender unwraps pieces without UVs onto a shared texture. UV seams may split vertices but the triangles stay in place. Where there is no base texture, the fit uses joint boundaries, depth and normal edges.
The body fit uses the existing texture to locate details inside the silhouette. It keeps the silhouette fit where the two directions disagree. The most direct visible drawing supplies each patch. Hidden areas use a palette learned from the original texture and drawings. The report counts coverage in occupied texture pixels before the head pass. The unlit preview starts at the front and turns in 45 degree steps. Its second row starts at 22 degrees.
To change the shape first, give head_fit on a static assembly with transforms applied. In points name crown, chin, eyeL, earL and other landmarks in scene XYZ. In views give front and optionally left and right with the same names and [x,y] drawing pixels from the top left. Each view needs crown, chin and at least one eye and ear (names starting with eye and ear). Use solids to list the pieces to bend together, including eyes. List eyes again in rigid to translate them without deformation. The fit uses one uniform scale per drawing. Corrections over 12% of head height are skipped. Read head_fit in paint.json for skipped names and distances in scene units. Check the fitted solids for intersections and mark any close-up landmarks on the corrected guides. Always start with the original mesh.
For a built head give head_parts and piece_colours. Run once without close-ups for 1024 pixel guides named head-front.png through head-right.png in the step folder. The camera frames the named parts except cloth and complexion. Use complexion for ears and neck to match the face and soften the shadow below the jaw. Mark matching points from the top left in the actual drawing and guide, for example landmarks.front starts with [[[130,112],[401,350]],[[205,112],[602,350]],[[168,150],[510,490]]]. Spread the points across both eyes, nose, mouth and chin. Add head_front and optionally the other close-ups with corresponding pairs. Use the same parts between runs. Missing views use the main colour where none of the supplied views see the surface. Hair and beard protect neutral strands. Eye assumes a separate sphere with slit pupil and takes the iris colour from piece_colours. Drawing allows all colours. The close-up pass needs Blender and repacks head UVs into dedicated 2432 pixel textures.
Resource estimates use one figure with 34,740 triangles, a 2048 × 2048 texture and four drawings on one CPU thread, rounded up. Disk covers the three outputs.

For an isolated textured object, set `head=off` and `body=shaded`. The front sets the light and contrast for shared neutral and coloured materials. Where the mesh has a thin inner wall, the lining takes one median tone with a soft edge. Check deep folds and the meeting of different patterns in the preview.

## Example brief

```json
{"goal": "charpaint", "input": "$model", "front": "$front", "left": "$left", "back": "$back", "right": "$right"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe charpaint --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required | One upright figure facing +Z, with +Y up. |
| `head_front` | `image` | Optional | Optional front head close-up paired with landmarks. |
| `head_left` | `image` | Optional | Optional left head close-up paired with landmarks. |
| `head_back` | `image` | Optional | Optional back head close-up paired with landmarks. |
| `head_right` | `image` | Optional | Optional right head close-up paired with landmarks. |
| `reference` | `glb` | Optional | Optional textured figure aligned with the input. Guides hidden materials with matching surface normals. |
| `front` | `image` | Required | Front cutout on transparency. |
| `left` | `image` | Required | Profile facing the left edge of the picture. |
| `back` | `image` | Optional | Rear cutout in the same pose. |
| `right` | `image` | Optional | Profile facing the right edge of the picture. |
| `body` | `str` · `"shaded"`, `"flat"`, `"keep"` | `"shaded"` | Shaded keeps tonal variation. Flat uses solid swatches. Keep takes an already painted body unchanged. |
| `head` | `str` · `"figure"`, `"only"`, `"off"`, `"keep"` | `"figure"` | Figure estimates the neck. Only treats the entire mesh and all drawings as a separate head. Off uses the body method everywhere. Keep leaves a finished head untouched. |
| `body_node` | `str` | `null` | With head=keep and two textured solids, name the body node. The other solid keeps its own material. |
| `head_from` | `num` · > 0, < 1 | `null` | With head=keep on one solid, protect everything from this fraction of total height above the feet upwards. |
| `head_fit` | `object` | `{}` | Optional shape correction before painting. Give points in scene XYZ, matching views in pixels, names of solids to bend and optional rigid eye names. |
| `head_parts` | `object` | `{}` | Map named head solids to skin, hair, beard, cloth, eye, complexion or drawing. Supply their base colours in piece_colours. |
| `landmarks` | `object` | `{}` | For each close-up supply at least three pairs of [drawing pixel, head camera pixel], each pixel given as [x,y]. |
| `piece_colours` | `object` | `{}` | Main colours by node name as #RRGGBB. They fill hidden surfaces and exclude foreign hues. |
| `outline` | `bool` | `false` | Add a dark outline to the preview for ink drawings. |

## Outputs

Primary file `painted.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `painted.glb` | `glb` | Yes |
| `views.png` | `image` | Yes |
| `paint.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 620 | 7 | 14 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check cheeks, hairline, cuffs and narrow straps between angles. A different pose or a raised hand can put marks on the wrong surface. For flat or outlined figures, use a separately finished head solid with head=keep.

Use `./art describe charpaint --full` for integrity overrides.
