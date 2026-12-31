---
audience: caller
covers: [tools/artpipe/retarget*.py, tools/artpipe/loose_cloth.py, tools/artpipe/motions.py]
verified: 4f35f1ff4
---
# retarget: a ready motion on a rigged model
Read when: moving a rigged character with a library clip or your own BVH, FBX or GLB

Fields and defaults: `./art describe retarget`.

```sh
./art motions list
./art motions fetch walk
./art make retarget '{"input":"input/rigged.glb","library":"walk","root_motion":false,"loop":true,"fps":24}'
```

Replace `library` with `motion` for approved BVH, FBX or GLB files. Select a named `clip` in a multi-action GLB or FBX. Use `trim:[0.2,1.2]` in seconds and `scale` for translation.
Map source names to targets with `"bone_map":{"LeftArm":"upperarm.l"}`. Set `auto_map:false` for manual mapping only. Inspect `mapping.json` for missed joints, especially on unnamed skeletons.
Retarget keeps the bound mesh's positions and triangle indices. Within a dense, non-morphing primitive, split copies along shared edges get matching skin weights. `reconciled_seams` counts the vertex groups adjusted in the output.
Retarget accepts existing boundaries on multipart characters. It rejects new open or non-manifold edges, additional components, changed triangle geometry and new splits in seam weights. See `retarget_topology` in `glbcheck.json` for input counts and changes. Set `strict_topology:true` to require a closed manifold even when the input has openings.
With `"arms":"clip"` and `"reference_pose":"rest"`, retarget aligns the upper arms and forearms with the source before applying its motion. This keeps a raised hand up even when the figure rests with its arms down. A hand follows its forearm’s correction unless both skeletons show the hand direction through finger joints or a BVH end site.
Use `"reference_pose":"first"` to transfer changes from the first trimmed pose onto the target's rest pose, for example when binding lowered arms to a T-pose source.
Loops close rotations and vertical motion while retaining requested travel. Omit the duplicate end pose when sampling `animated.glb` with `dirsprite`.

Check `warnings` in `mapping.json` or the run result. Retarget compares mapped limb directions in world space at each output frame. It warns when the median difference exceeds 45 degrees or the clip moves a limb at least 30 degrees from its starting direction while the result moves it less than 5. This excludes deliberately lowered arms and rescaled strides. When the palm and mapped finger joints are visible in both skeletons, it also warns if the first finger segment bends more than 45 degrees further against the palm than in the clip (median). The first-pose option checks only for missing motion. Review the skin as well, especially where hands meet the body.

Bent knees and feet behind the hips can come from the library clip itself. The library's walk is a march that lifts the thigh to about 80 degrees. `stride` makes the legs swing less, with the lower foot kept on the ground. The walk takes 0.35 without being asked, which lifts the thigh by about 33 degrees as in an ordinary walk. `"stride":1` gives the march. Other clips keep their own swing unless you set it.

A clip turns each bone from its rest pose, and the figures of the library are stout and hold their arms wide. So in `walk` and `idle` the arms are set anew from the shape of your model, whether it rests in a T, an A or with lowered arms: they hang beside the body with slightly bent elbows, swing in the rhythm of the clip and stand off just far enough to clear hips and skirt. `arms` in `mapping.json` gives that angle for each side. `"arms":"clip"` keeps the arms of the clip, and `"arms":"hang"` lowers them in any other clip, for example your own walk. If they cannot hang freely within 35 degrees, as with a very stout body or a large object in the hand, the arms take the directions of the clip, which can be far out to the side, `hang` is false and a warning says why. It needs `"reference_pose":"rest"`.

## Skirts, coats and aprons

Cloth that hangs over both legs has no bone of its own, so a lifted knee would come through it. Retarget finds such cloth and hangs it from a net of 80 joints, `cloth_00_0` to `cloth_15_4`: 16 around the waist, 5 from there to the hem. The solver of [clothbake](../../../tools/artpipe/capabilities/clothbake/README.md) moves the net over the legs, held at the waist. So the cloth lies on the front of a lifted thigh and falls from the knee, and the sides and the back stay down. This takes 3 to 30 seconds for each clip on the processor. Clips the model came with get it as well. The mesh itself stays as it is, and engines play the result as an ordinary skin. Check the joint limit of the target if it is a small device.
`cloth` in `mapping.json` measures the clip `before` and after, each at its worst frame:

- `leg_through`: share of the leg surface outside the cloth it belongs under. A warning comes above 1%.
- `hem_rise`: how far the hem rises against its height at rest, as a share of the length of the cloth. A warning comes above 40%.
- `underside_seen`: share of the visible cloth that shows its inner side from the front, beyond what shows at rest. A warning comes above 10%.

The better of both versions is kept. A `reason` says why cloth stays as it was: trousers, short hems, bodies closed underneath, or a clip that would not look better. In a run or a march the thigh comes up nearly level, and there the hem of any skirt rises. There is no wind, and arms do not touch the cloth. `"cloth":false` turns the step off.

## Contact repair

```json
{"goal":"retarget","input":"input/rigged.glb","library":"walk","fps":24,"contacts":[{"joint":"foot.l","start":2,"end":7,"blend":2},{"joint":"hand.r","start":4,"end":6,"target":[-0.5,1.1,0.3]}]}
```

`retarget` and `mocap` accept the same optional `contacts` list. Use actual target joint names and inclusive zero-based output frames after trimming and sampling. The solver pins the joint origin and orientation at the first sample of each interval. An optional fixed world target overrides position in glTF metres (+Y up). `blend` adds transition frames on each side, zero by default. Leave space between windows for the same joint. Each endpoint needs two direct, nonzero parent links below the motion root, positive uniform scales and a chain separate from other endpoints. For mocap the root is the mapped hips.

The two-link solve keeps bone lengths and adjusts root position for reach. `root_motion:false` on retarget permits vertical adjustment only. Conflicting targets can leave residual error. A window touching a loop boundary can change the seam. Review the unpinned joints, transitions and floor height. This holds the ankle or wrist, with no floor or prop detection. `mapping.json` or `motionqa.json` records root offsets in glTF metres and before/after maxima for target error, horizontal slip per sample, chain second differences and rotation steps near each window. Motion QA retains raw tracks and scores the repaired animation. Its `max_jitter_m` is the largest second difference on the output rig and is what raises a `jitter` warning above `jitter_m`. `max_high_frequency_m` is a fourth difference divided by 6, reported for information only, since it ignores smooth acceleration and must not stand in for that gate. A clip that is byte-identical to an earlier take has not been fixed, however low its warning count reads, so compare the outputs as well as the numbers.

## Editing character clips

Retarget appends its take, adding a numeric suffix on name collisions. Read `mapping.json` for the final clip name. Use several blend frames for eased contact entry and release. The peak metrics include the whole transition. Mocap smooths in both time directions to avoid a delayed stop.
Use [motionlayer](../../../tools/artpipe/capabilities/motionlayer/README.md) after either step. For example, `{"goal":"motionlayer","input":"input/body.glb","layers":[{"name":"Breath","rotations":{"chest":[[0,0,0,0],[1.5,-2,0,0],[4,0,0,0]]}}],"vrma":[{"clip":"Breath"}]}` replaces or creates only Breath. Use the same layer name to change the loop. Edit from an earlier copy to avoid accumulating unused binary tracks.
Key a hip shift with both ankle contacts held across the loop, and put blinks or head turns in separate layers. For speech use [lipsync](../../../tools/artpipe/capabilities/lipsync/README.md) with an optional last word end, then [faceanim](../../../tools/artpipe/capabilities/faceanim/README.md) with `name` and `expression_name`. Rerun just the mouth with its original name and omit expressions to keep the emotion take.
To retime one gesture use `"retime":[{"clip":"Capture","joints":["upperarm.l","lowerarm.l"],"keys":[[0,0],[0.4,0.55],[1,1]]}]`. Recheck contacts and rebake any dependent spring layer after changing its driver. For a rigid panel use `attachments` on the model copy. It changes selected skin weights across every clip.
