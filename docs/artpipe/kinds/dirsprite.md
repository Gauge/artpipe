---
audience: caller
covers: [tools/artpipe/dirsprite*.py]
verified: 573d3c586
---
# dirsprite: render model views as sprites
Read when: turning a model or rigged action into registered sprite views

Supply a self-contained binary glTF (`.glb`) with embedded buffers and textures. `./art run workflows/artpipe/dirsprite.json` uses a procedural prop. See `./art describe dirsprite --full` for all settings.

```sh
./art make dirsprite '{"input":"input/rig.glb","directions":8,"clips":["Idle",{"name":"Walk","fps":12,"start":0,"end":7,"root_motion":"in-place","events":[{"frame":2,"tag":"step"}]}],"sockets":["Hand"],"passes":["albedo","normal","depth","orm"]}'
```

Omit `clips` for the first animation or one static pose. `start` and `end` are inclusive zero-based frames at the selected frame rate. Use `frames` instead of `end` for a count. Events index output frames from zero. Omit the frame range and stride on both clip and step for a whole action. To inspect one angle, use `directions: 1` and a low frame rate. Read `sample_ranges` in the plan and in the result; `dirsprite.json` records each clip's `start`, `fps`, `stride` and `count`. For a custom action, `poses` holds local joint rotations in degrees from rest and `clips[].keys` gives one pose per sample.

`root_motion` can keep travel or remove horizontal translation and yaw with `in-place`, vertical translation with `lock-z`, or both with `lock-xyz`. Set `root` for an ambiguous rig. Whole looping actions can omit the matching end pose. An explicit range keeps it. Check `loop_match` and the seam. Socket positions use top-left pixel coordinates.

`angle` starts the orbit from Blender −Y toward +X. `mirror: true` reuses stored views. Read `source` and `mirror_x` and flip socket X and camera-normal X along with the picture. Edge-on cards can give `empty_frames`. One camera fit covers all clips and directions. Inspect clipping if you override its span, distance or padding. The default pivot is the ground under the model centre.

`atlas.png` holds lit colour. Read `albedo` and `emissive` as standard colour, and `normal`, `depth`, `ao`, `orm` and `id` as linear data. Decode normals as RGB × 2 − 1 in the reported `normal_space`. `tangent` is separate from the view normal. Decode linear 16-bit depth using `camera.depth_range` and the colour alpha. Packed `orm` stores occlusion, roughness and metallic. An object ID is red + 256 × green in bytes. Data passes are unaffected by colour denoising.

`dirsprite.json` locates poses, events, frame times and views. Use `@views/atlas.json` with `flipbook`, or `@views/clips/00/00/frames.json` for one take. Use the orthographic colour, atlas and view report together for [pixelanim](../../../tools/artpipe/capabilities/pixelanim/README.md).

## Controlled shots

Custom `lights` or `hdri` replace the studio. Each disk light faces the model centre. Supply `position` as a nonzero offset from the centre in Blender Z-up coordinates, a positive `size` for its diameter, nonnegative `power` in watts and three linear `color` values from 0 to 1. For example, `"lights":[{"position":[-2,-3,2],"size":1.2,"color":[1,0.9,0.8],"power":120}]`. Use a 2:1 high dynamic range or OpenEXR panorama. Disable mirroring for these inputs, anchors, silhouettes or stereo views.

Perspective uses horizontal sensor fit. To match `camfit`, set `lens_mm` to focal pixels × sensor width / image width. Allow extra padding with radial distortion or positive stereo `eye_separation`. Each entry in `anchors` is `[x,y,z,u,v]` with the glTF position followed by expected top-left pixel coordinates at the first pose. A same-size `silhouette` checks overlap at threshold 128. Compare the report and inspect highlight clipping, shadows and silhouettes. These inputs check the camera without optimizing it.
