# charrig

Give a bare figure in the shared base layout its whole rig: body, fingers, jaw, eyes, lids, brows and mouth, proven in poses and a short film.

The figure must follow the shared base layout in point order and UVs, with 53 bones that rest without a turn. The meshes are named skin, eye_l, eye_r, teeth_up, teeth_low and tongue. Any height and build works because every size is read from the figure itself. Teeth and tongue keep the shape and rest position of the model. Only when they show between the closed lips are they set closer to the middle, just as far as it takes (teeth_closer_percent in rig.json). In squat and arms forward the arms open until the hands are 20 mm apart (arms_open_degrees). The lower teeth and the tongue turn with the jaw.
Joint weights are fitted again for deep bends, and correcting shapes fill shoulders, elbows, hips and knees where weights alone lose volume. In each region a shape is only as strong as it helps in squat, bow, step and bent arms, measured by volume, crossing surfaces and sharp edges. A belly that stands out yields to the thighs, and trunk and hips bent together may get a shape of their own. Helper bones spread the turn of the forearm, upper arm and thigh. Fingers close until they meet the figure's own palm.
rig.glb has VRM bone names, 27 face shapes such as blinkLeft, browUp, jawOpen, aa and oh, and one clip called check with a walk, all poses and the face. The clip carries the weights of the correcting shapes. For your own movement drive them by the rule in extras.correctives of the skin mesh. The jaw bone and the jawOpen shape give the same mouth, so use one of them at a time. The skin keeps the points of the model. For a rounder outline refine head, neck and hands as the last thing: python tools/artpipe/finer_skin.py dressed.glb dressed_fine.glb --model model.npz.
A painted skin or eye of the model is kept in rig.glb and in the pictures. poses.png shows each pose before and after the repair. faces.png shows every movement of the face from the front and from the side. rig.json counts surfaces that cross each other and the volume in every pose. Its faults name an eye that stays open at a full blink, teeth that show at rest and lips that part in a smile or frown. Squat and long step of the clip stop where the belly lies on the thighs; rig.json gives that hip angle as hip_limit_degrees. With camera the pose pictures use the sheet's own view and shrink only when a limb would leave the picture.

## Example brief

```json
{"goal": "charrig", "input": "$figure"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe charrig --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required | Figure in the shared hm08 layout with skin, eyes, teeth and tongue as named meshes, bones and weights. |
| `camera` | `json` | Optional | Camera file of the character sheet. The pose pictures are then taken through it. |
| `film` | `bool` | `true` | Also make film.mp4 with a walk, poses, a full turn, hands and face. |

## Outputs

Primary file `rig.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `rig.glb` | `glb` | Yes |
| `poses.png` | `image` | Yes |
| `faces.png` | `image` | Yes |
| `film.mp4` | `video` | Yes |
| `rig.json` | `json` | Yes |
| `pose_rest_000.png` | `image` | Yes |
| `pose_rest_090.png` | `image` | Yes |
| `pose_arms_up_000.png` | `image` | Yes |
| `pose_arms_up_090.png` | `image` | Yes |
| `pose_squat_000.png` | `image` | Yes |
| `pose_squat_090.png` | `image` | Yes |
| `pose_walk_000.png` | `image` | Yes |
| `pose_walk_090.png` | `image` | Yes |
| `pose_fist_000.png` | `image` | Yes |
| `pose_fist_090.png` | `image` | Yes |
| `pose_mouth_open_000.png` | `image` | Yes |
| `pose_mouth_open_090.png` | `image` | Yes |
| `pose_blink_000.png` | `image` | Yes |
| `pose_blink_090.png` | `image` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `cv2` |
| Commands | `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2600 | 12 | 150 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models mpfb2

## Review

Look at the shoulder with raised arms, the front of the hip in squat and bow, and the open mouth in the film. Toes bend together. Crossing surfaces that remain in fist and squat are soft parts pressed together.

Use `./art describe charrig --full` for integrity overrides.
