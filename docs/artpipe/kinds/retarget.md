---
audience: caller
covers: [tools/artpipe/retarget*.py, tools/artpipe/loose_cloth.py, tools/artpipe/motions.py]
verified: 573d3c586
---
# retarget: transfer motion to a rigged model
Read when: applying a motion clip to a character or repairing contact

Use a skinned binary glTF (`.glb`) from [rig](rig.md) or a compatible external rig. Read `./art describe retarget --full` for fields.

```sh
./art motions list
./art motions fetch walk
./art make retarget '{"input":"input/rigged.glb","library":"walk","root_motion":false,"loop":true,"fps":24}'
```

Choose `library` or `motion`. Use approved BVH, FBX or GLB motion files and select a unique named `clip` when a GLB or FBX contains several actions. `trim` uses seconds and `scale` changes root translation. For unmatched joints, use a one-to-one `bone_map` from source to target, for example `{"LeftArm":"upperarm.l"}`. Set `auto_map: false` to use that map alone. Check `mapping.json` for missed joints, warnings and the final clip name. Retarget appends a take and gives colliding names a numeric suffix.

The transfer retains mesh positions and triangles. It can reconcile weights where split copies of vertices share edges. It rejects new open or non-manifold edges, additional components, changed geometry and new seam splits. Read `retarget_topology` in `glbcheck.json`. Set `strict_topology: true` to require even inherited boundaries to be closed.

Use `reference_pose: "rest"` with `arms: "clip"` to transfer upper and lower arm directions. Use `reference_pose: "first"` to apply changes from the first trimmed pose relative to the target rest, for example from a raised-arm source to a lowered-arm target. `arms: "hang"` requires `rest`. It is the default for walk and idle with that reference. If the arms cannot hang clear of the body it retains clip directions and reports why. Review hands, seams and limb angles. A hand can follow the forearm correction if either skeleton lacks hand direction.

Library walk uses a reduced `stride`. A value of 1 retains the original march. Loops close rotation and vertical movement while keeping requested travel. Omit a duplicate closing pose when sampling [dirsprite](dirsprite.md).

## Skirts, coats and aprons

Loose cloth below the hips can receive a separate joint grid, simulated around the legs and held at the waist. Check the joint budget of the playback target. Read `cloth` in `mapping.json`, including worst-frame `leg_through`, `hem_rise` and `underside_seen`. The report explains when the original is kept, such as a short hem or a solve that would look worse. Inspect front and side at speed. The solver does not handle wind or contact with the arms. `cloth: false` keeps the original binding.

## Contact repair

```json
{"goal":"retarget","input":"input/rigged.glb","library":"walk","fps":24,"contacts":[{"joint":"foot.l","start":2,"end":7,"blend":2}]}
```

Retarget and [mocap](../../../tools/artpipe/capabilities/mocap/README.md) share `contacts`. Give actual target joint names and inclusive zero-based output frame numbers after trim and sampling. The first pose gives position and orientation. Optional `target` overrides the position in glTF world metres, +Y up. Add `blend` frames outside the window for soft transitions. Leave space between windows for one joint. Each endpoint needs two direct nonzero parent links below the motion root, positive uniform scales and a separate chain from other endpoints. With mocap the root is mapped hips.

The solve keeps bone lengths and can translate the root for reach. Retarget with `root_motion: false` allows vertical adjustment only. There is no floor or prop detection. Conflicting pins can leave residual error and a boundary pin can change a loop seam. Read `contacts` in `mapping.json` or `motionqa.json` for root offsets, target error, slip, second differences and rotation steps. `max_jitter_m` is the deciding motion quality warning metric. The high-frequency measurement is advisory. A byte-identical clip retains the original defect even if the warning count is low. Compare the clips at playback speed and check unpinned joints.

## Editing character clips

Use [motionlayer](../../../tools/artpipe/capabilities/motionlayer/README.md) for retiming or a separate named clip. Work on a copy. Editing an existing layer name replaces that clip. Recheck contact and rebake a dependent spring layer after retiming. `attachments` changes selected shell weights across all clips. Keep speech and expressions as separate named layers when using [faceanim](../../../tools/artpipe/capabilities/faceanim/README.md).
