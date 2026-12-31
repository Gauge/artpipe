# keypoints

Find named points with confidence: joints, hands and face of people, animal joints, and shape anchors of any subject.

keypoints.json (artpipe.keypoints/1) uses canvas pixels, top-left origin, y down. subjects lists each person or animal with kind, box, body_confidence, side_agreement and points: {name: {x, y, confidence, source}}. l_ and r_ are the subject's own sides. People get body, feet, 21 points per hand and 68 face points; animals get 17 points. Every pose runs twice, once mirrored, and points that move between the passes lose confidence; side_agreement below 1 means left and right are in doubt. geometry describes the mask, the transparency or a flat backdrop's silhouette: centroid, extremes, contact points, principal axis, and symmetry axis with score. It is null when there is no silhouette. A cast shadow on a backdrop counts as part of the silhouette, so give a mask for exact contacts. With layerset, pivots gives each layer x, y, source, parent and confidence. Drawn animals and crossed legs are the weak spots. Select sam3d_body explicitly for human joints and approximate visibility. It runs under a card lease and uses SAM 3 person masks unless you supply a box or mask. It reports original positions, including off-mask points, and camera depth order per person. It has no dense face landmarks and does not distinguish mannequins, posters or statues from people by policy. SAM License terms are recorded in docs/artpipe/LICENSES.md.

## Example brief

```json
{"goal": "keypoints", "input": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe keypoints --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Picture or layer (RGB or RGBA). |
| `mask` | `image` | Optional | The subject in white, same size. Gives exact shape anchors and selects the subject. |
| `layerset` | `layerset` | Optional | layerset.json of the same picture. Adds pivots (a joint per part where trusted) and reuses already-found figure masks for sam3d_body. |
| `elements` | `layerelements` | Optional | elements.json from layerfind. Reuses already-found figure masks for sam3d_body without running SAM 3 again. |
| `engine` | `str` · `"auto"`, `"dwpose"`, `"sam3d_body"` | `"auto"` | auto uses DWPose and reports an advisory engine suggestion. Select sam3d_body explicitly for human joints with depth and visibility on CUDA. |
| `subject` | `str` · `"auto"`, `"person"`, `"animal"`, `"object"` | `"auto"` | auto finds people and animals (needs dwpose; rtmpose-ap10k is optional under auto and required for animal via ./art install --component rtmpose-ap10k). object reports shape anchors only and needs no weights. |
| `box` | `list` | `null` | One subject as [x0, y0, x1, y1] in pixels (x0 < x1, y0 < y1). |
| `parts` | `list` | `null` | For people, any of body, hands, face. All three when omitted. |
| `min_confidence` | `num` · 0 to 1 | `0.3` | Points below this are left out. |

## Outputs

Primary file `keypoints.json` via `onnx`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `keypoints.json` | `json` | Yes |
| `preview.png` | `image` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2`, `onnxruntime` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2048 | 32 | 10 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

In preview.png the subject's left is red and its right is blue. Check that sides are right and that faint (unsure) lines are not used as joints.

Use `./art describe keypoints --full` for integrity overrides.

## Known issues

- Its bench fails: 84 of 94 cases pass. Drawn animals usually have one or two points out of place.
- Crossed legs in a three-quarter view can exchange left and right below the hips.
- Fingers of a hand against the body, such as hands on hips, are rough.
- sam3d_body: its builder counted 18 of 18 people against 15 of 18 with dwpose, on pictures of their own choice. Nobody else has repeated the count, so auto stays with dwpose.
- Statues and posters count as people: with sam3d_body a statue and a poster figure got full skeletons at 0.97 and above, with dwpose the statue did. Look at preview.png and drop them, or name the real person with box or mask. Empty clothes on a hook got none.
- sam3d_body can put a hidden arm where the hand is not. Such joints say guessed: true and visibility: covered; check them against the picture.
- Confidence says how sure the position is, not that the point is visible. The far eye in a side view is still placed.
