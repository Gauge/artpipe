# basemesh

Fit one closed mesh with the figure's own face to drawings of its bald, plain base from four or more sides.

Results vary from one input to the next. Look at each one before you use it.

Give pictures of one adult figure without hair and clothes, as a smooth shop dummy, all from the cameras in camera.json. Arms stay clear of the body, feet stand side by side.
Every figure gets the same 13,380 skin points, so rigs, garments and paint fit all of them. The skin is closed. Eyeballs, teeth and tongue are pieces of their own, and the lips can open into a mouth. The 53 joints and weights lie in model.npz and model.glb, metres, +Y up, facing +Z.
The front drawing decides, the other sides give depth. Both sides of the figure are made alike. Give the clothes taken off the figure too, each alone on transparency from the left and the right (clothes_left, clothes_right): where they lie close they set how deep chest and belly are, and side_090.png and side_270.png show the drawings corrected so. Loose cloth, hair and straps do not count. A scar or another mark belongs to the colours, not to the shape.
skin.png holds the colours in a layout all figures share, and model.glb carries it. The light of the drawings is taken out. The front decides all of the face. The sides and the back only give marks behind it. Skull, neck, ears, hands and feet get one plain tone each. With the dressed sheet and its garments (sheet_front, clothes_front, better the back too) forearms, neck and nape carry skin where the sheet shows it, and the dummy's grey starts under the cuff and the collar. The sheet's lines on the face count only where both sides of them stand in the same light. A line painted on the face that the dressed sheet does not show fails the check, and check.json names the place. Where one half of the drawn face lies in the shadow of a lamp, the other half gives the colour. When the words call the figure heavy, or broad from 50 years on, its waist is held to the drawing instead of the usual limits. Folds, hollow cheeks and a heavy brow of the front drawing become shape as well. For fine brows and scars add the head of each side drawn again enlarged (head_front and so on). It is found in the whole drawing by itself.
camera.json is for all later steps. Give the dressed figure of the sheet from all four sides (sheet_front, sheet_left, sheet_back, sheet_right) and the clothes from the front and the back as well: then all sides share one lens, one middle row and one tilt, found from hair, soles and the edges of the garments, and check.json says whether the head lies under the drawn hair. The bare drawings stray by themselves, so their cameras stand under base_views. Compare only the renders with those. Without the sheet, camera.json holds the cameras of the bare drawings. A drawing more than 6 % or 45 pixels off, or one whose outline still misses, is left out and named in step.json under left_out. Draw it again. If both sides fail, the step stops. MediaPipe reads the points of the face from the drawing and from the model itself, so its habits cancel out.
Look at sheet.png and head.png first: drawings above, model below. check.json lists every measured value with its limit. MediaPipe runs beside ComfyUI, which does not have to be started.

## Example brief

```json
{"goal": "basemesh", "front": "$front", "left": "$left", "back": "$back", "right": "$right", "camera": "$camera", "words": "A tall man of forty", "age": 40}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe basemesh --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `front` | `image` | Required | The bald, plain base alone on transparency, seen from the front. This drawing decides. |
| `left` | `image` | Required | The figure's own left side: it looks to the left edge. |
| `back` | `image` | Required | Seen from behind. |
| `right` | `image` | Required | The figure's own right side: it looks to the right edge. |
| `front_left` | `image` | Optional | Turned by 45 degrees between front and left. Adds depth to the face. |
| `front_right` | `image` | Optional | Turned by 45 degrees between front and right. Adds depth to the face. |
| `back_left` | `image` | Optional | Turned by 45 degrees between back and left. |
| `back_right` | `image` | Optional | Turned by 45 degrees between back and right. |
| `head_front` | `image` | Optional | The head of front drawn again enlarged. Gives finer colours. |
| `head_left` | `image` | Optional | The head of left drawn again enlarged. Gives finer colours. |
| `head_back` | `image` | Optional | The head of back drawn again enlarged. Gives finer colours. |
| `head_right` | `image` | Optional | The head of right drawn again enlarged. Gives finer colours. |
| `head_front_left` | `image` | Optional | The head of front_left drawn again enlarged. Gives finer colours. |
| `head_front_right` | `image` | Optional | The head of front_right drawn again enlarged. Gives finer colours. |
| `clothes_front` | list of `image` | Optional | Every garment alone on transparency, placed as in the sheet, seen from the front. Its upper and lower edge tie the four sides of the sheet together. |
| `clothes_back` | list of `image` | Optional | The same from behind. |
| `clothes_left` | list of `image` | Optional | Every garment alone and whole on transparency, placed as in the sheet, seen from the same side as left. The body gets its depth from the innermost one at each height. |
| `clothes_right` | list of `image` | Optional | Every garment alone and whole on transparency, placed as in the sheet, seen from the same side as right. The body gets its depth from the innermost one at each height. |
| `sheet_front` | `image` | Optional | The dressed figure of the character sheet alone on transparency, seen from the front. All four sides together give the camera garments are placed with. |
| `sheet_left` | `image` | Optional | The dressed figure of the character sheet alone on transparency, seen from the same side as left. All four sides together give the camera garments are placed with. |
| `sheet_back` | `image` | Optional | The dressed figure of the character sheet alone on transparency, seen from behind. All four sides together give the camera garments are placed with. |
| `sheet_right` | `image` | Optional | The dressed figure of the character sheet alone on transparency, seen from the same side as right. All four sides together give the camera garments are placed with. |
| `body` | `glb` | Optional | The model.glb of an earlier step of the same figure, with its model.npz beside it. Its body stays point for point, only the head, the neck and the hands are new. So clothes fitted to it stay valid. body_parts keeps less. |
| `camera` | `json` | Required | The camera.json of the character sheet: distance, height and lens of every angle. |
| `words` | `str` | Required | Who the figure is, such as "A tall woman of forty". |
| `age` | `num` · 18 to 120 | Required | Adults only. |
| `trunk` | `str` · `"own"`, `"block"` | `"own"` | Only own works. Short or big-headed figures with a closed block trunk are refused. |
| `body_parts` | `str` · `"all"`, `"limbs"` | `"all"` | What stays of the earlier body. limbs keeps legs, hips, forearms and the places of the hands, and takes trunk, shoulders and upper arms from the drawings again. |

## Outputs

Primary file `model.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `model.glb` | `glb` | Yes |
| `model.npz` | `file` | Yes |
| `skin.png` | `image` | Yes |
| `render_000.png` | `image` | Yes |
| `render_090.png` | `image` | Yes |
| `render_180.png` | `image` | Yes |
| `render_270.png` | `image` | Yes |
| `side_090.png` | `image` | Yes |
| `side_270.png` | `image` | Yes |
| `sheet.png` | `image` | Yes |
| `head.png` | `image` | Yes |
| `camera.json` | `json` | Yes |
| `check.json` | `json` | Yes |
| `step.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1700 | 20 | 330 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models mpfb2, mediapipe-figure, hand_landmarker

## Review

Compare the head from all sides with the drawings, then hands, feet and shoulders. Values that miss their limit are printed at the end of the run.

Use `./art describe basemesh --full` for integrity overrides.
