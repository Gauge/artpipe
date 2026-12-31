# motionlayer

Create and replace named joint, expression and spring clips, retime selected joints and export VRM Animation.

Work on a copy. Only requested tracks and skin streams are appended. A layer name replaces that entire clip in its old slot. Names must resolve uniquely. Order is attachments, retime, layers, vrma. Read layers.json for changed channels and files.
Use attachments like [{"node":"Body","primitive":0,"vertices":[12,68],"joint":"chest"}] to keep panels with a torso. Each vertex selects a whole disconnected shell, including ordinary UV seams. Use only on multipart meshes. Pick vertex indices again if the primitive or vertex order changes. Check the selected vertex counts in layers.json. This binding affects every clip.
Use retime like [{"clip":"Capture","joints":["upperarm.l","lowerarm.l"],"keys":[[0,0],[0.5,0.35],[1,1]]}] to move an accent. Only LINEAR or STEP joint tracks are supported.
Key rotations in local XYZ degrees after rest, translations in parent units from rest, weights in [0,1] by target name. Curves ease between keys and hold endpoints. End with the first values for loops. Use contacts as in retarget (inclusive frames, root defaults to hips) for a planted weight shift. For blinks use weights like {"Blink":[[0,0],[1,0],[1.06,1],[1.2,0],[4,0]]}.
glTF has absolute channels. To add layers, subtract local rest positions and default morph weights, and postmultiply by inverse(rest) × sample for rotations. animation.extras.targets records the active morph names. See faceanim for speech and expression clips on the same clock.
A spring layer uses "driver":"Capture","springs":[{"joints":["strand","tip"],"stiffness":1,"drag":0.4,"gravity":[0,-0.05,0]}]. Supply consecutive TRS nodes with a final tip, on separate chains outside the driver motion. Optional settle adds seconds holding the driver. Sphere offsets are joint-local, radii in metres. Check tail lag, penetration and the seam. No self-collision or cloth surface simulation.
Use the baked rotations with the driver, or send spring.glb (baked spring clips removed) to glbpack for VRM export. springs.json contains the VRMC_springBone 1.0 payload for these node indices. Never apply both. See [spring specification](https://github.com/vrm-c/vrm-specification/tree/master/specification/VRMC_springBone-1.0).
vrma writes one numbered .vrma per clip. Supply a +Z-facing VRM T-pose for joints. Only humanoid rotations and hips translation transfer. Use named weight targets for expressions, e.g. {"clip":"Speech","expressions":{"Open":"aa"}}. Other names are custom. Eye gaze and spring chains stay in glTF. See [VRM Animation](https://github.com/vrm-c/vrm-specification/tree/master/specification/VRMC_vrm_animation-1.0).

## Example brief

```json
{"goal": "motionlayer", "input": "$rig", "layers": [{"name": "Breath", "rotations": {"chest": [[0, 0, 0, 0], [1.6, -2, 0, 0], [4, 0, 0, 0]]}}, {"name": "Turn", "rotations": {"head": [[0, 0, 0, 0], [0.5, 0, 18, 0], [1, 0, 0, 0]]}}], "vrma": [{"clip": "Turn"}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe motionlayer --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required | Self-contained GLB from rig, charfit, retarget, mocap, faceanim or an earlier motionlayer. |
| `fps` | `int` · 1 to 240 | `30` | Sampling rate for new clips. Retime and VRMA keep source times. |
| `attachments` | `list` | `[]` | Bind selected connected shells rigidly to a joint. Use a mesh node name, primitive index and one vertex index per shell. |
| `retime` | `list` | `[]` | For each clip and list of joints give increasing [source, destination] times in seconds. First and last pairs must be identity. |
| `layers` | `list` | `[]` | Add or replace by name. Key [seconds,x,y,z] local rest offsets in degrees or metres, [seconds,weight] targets, or bake springs driven by a clip. |
| `vrma` | `list` | `[]` | Export each selected clip from a T-pose rig or expression clip. Optional bones map VRM roles to joints. Expressions map target names to VRM names. |

## Outputs

Primary file `animated.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `animated.glb` | `glb` | Yes |
| `layers.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 12 | 3 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Play each clip at 1× and orbit the character. Check feet, loose panels, rest pose, expression masks and release timing.

Use `./art describe motionlayer --full` for integrity overrides.
