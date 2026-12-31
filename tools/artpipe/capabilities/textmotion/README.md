# textmotion

Make a body motion clip from a sentence and put it on a rigged humanoid GLB.

Install with `./art install textmotion` (5.5 GB). Built with Meta Llama 3: a product that uses this kind has to say so, check `./art licenses` or `./art models`.
Write one sentence about one person: who, what, which way, which hand, in what mood. One or two actions fit a clip. For a longer performance make several clips.
With `rig` you also get animated.glb with the clip added as Motion. Travel is scaled to the height of the figure's hips, and preview.webp films the figure on the spot. Without `rig` preview.webp is a stick figure.
motion.bvh has 30 frames per second, metres, +Y up, facing +Z, a T-pose as rest and Mixamo joint names. To trim, close a loop, stay on the spot, hold a foot or map joints by hand, give it to `retarget` as `motion` (`{"kind":"retarget","input":"rigged.glb","motion":"@clip","loop":true}`).
poses.png shows eight poses from start to end, left limbs blue and right limbs orange, floor lines every half metre.
motion.json: travel_m is the way along X and Z, foot_contacts the frames in which each foot stands (first and last), scale the factor used for the figure, unmapped the limbs that found no joint.

## Example brief

```json
{"goal": "textmotion", "prompt": "A person walks forward and waves with the right hand"}
```

## Options

See `./art describe textmotion --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `rig` | `glb` | Optional | Rigged humanoid GLB, for example from `rig`. Without it you get the motion file alone. |
| `prompt` | `str` | Required | What one person does, in plain English ("A person walks forward and waves with the right hand"). |
| `seconds` | `num` · 1 to 10 | `4` | Length of the clip. |
| `steps` | `int` · 2 to 1000 | `100` | Sampling steps. Fewer are faster and rougher. |
| `guidance` | `num` · 0 to 10 | `2` | How strictly the motion follows the text. |
| `device` | `str` · `"cuda"`, `"cpu"` | `"cuda"` | cpu needs no graphics card and takes several minutes. |

## Outputs

Primary file `motion.bvh` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `motion.bvh` | `bvh` | Yes |
| `motion.json` | `json` | Yes |
| `poses.png` | `image` | Yes |
| `preview.webp` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `limbs_mapped` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `torch`, `safetensors`, `tokenizers` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 3000 | 8192 | 20 | 60 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

Models kimodo

## Review

Watch preview.webp at normal speed: does it show what the sentence says, do the feet slide or sink, do hands pass through the body. foot_slip_m_s in motion.json is the mean sliding speed of standing feet; NVIDIA's own samples lie between 0.02 and 0.09.

Use `./art describe textmotion --full` for integrity overrides.

## Results

- Needs about 3 GB of GPU memory and 4–7 seconds of inference per clip (~1 minute total including loading, retargeting and preview).

## Known issues

- Strength is not always followed: "a high kick" came out at waist height.
- The text model is the small 4 bit version. Fine wording may get lost.
- Fingers, face and props are not animated. Hands follow as a whole.
- Nothing keeps the feet still. They can slide a little, more on figures with unusual leg lengths.
- Bulky figures can cut through themselves, because the clip was made for a person of normal build.
- One person only, on a flat floor. The clip knows nothing about walls, chairs or a second figure.
