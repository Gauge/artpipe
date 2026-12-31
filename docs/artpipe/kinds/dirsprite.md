---
audience: caller
covers: [tools/artpipe/dirsprite*.py]
verified: 4f35f1ff4
---
# dirsprite: sprites of a 3D model
Read when: rendering a GLB as sprites from one or more directions

Fields and defaults: `./art describe dirsprite`.

Run `./art run workflows/artpipe/dirsprite.json` for eight views of a procedural prop. Use `./art describe dirsprite` for options.
For a rig, try `./art make dirsprite '{"input":"input/rig.glb","directions":8,"clips":["Idle",{"name":"Walk","fps":12,"start":0,"end":7,"root_motion":"in-place","events":[{"frame":2,"tag":"step"}]}],"sockets":["Hand"],"passes":["albedo","normal","depth","orm"]}'`.

- Supply a self-contained GLB. Omitting `clips` selects its first animation or one static pose. At the selected fps, `start` and `end` are zero-based and inclusive. Use `frames` instead of `end` for a count. Events index output frames from zero.
- `frames` counts samples from the start you chose. With the default 12 fps and stride 1, `frames:8` shows 0 through 0.583 seconds. For the whole animation omit `frames`, `start`, `end` and `stride` on both the step and the clip. For a quick look at a four-second loop, try `directions:1` and `fps:2`. Plan lists bounded ranges under `sample_ranges`. Run and status give actual sample times and the source duration, also saved as `source_seconds` in each clip of `dirsprite.json`.
- For a turntable set `directions` to the view count. For an action set `directions:1` and optionally `stride` to the interval between samples. Use `frames` for the number of samples.
- On a skinned GLB, `poses` maps pose names to local joint XYZ rotation offsets in degrees from rest. Mix action names with keyed clips such as `"poses":{"rest":{},"tilt":{"head":[10,0,0]}},"clips":[{"name":"nod","keys":["rest","tilt","rest"]}]`. Each key supplies one frame. Add `"passes":["depth"]` for a registered depth atlas.
- `root_motion` defaults to `keep`. Use `in-place` for XY and yaw, `lock-z` for Z only or `lock-xyz` for both. Set `root` to a bone or object for ambiguous rigs. Clip deltas are [dx,dy,dz,dyaw] in Blender units and radians.
- The first and last deformed poses determine `loop_match`. Override playback with `loop`. A whole action with matching first and last poses, looping enabled, and more than two samples leaves out its closing frame, which repeats the first (its root motion moves to the first). A range you choose with `end` or `frames` is kept as it is. `sockets` projects bone heads in pixels from the top left.
- Set `directions` to any positive count. Flat cards are empty when seen edge on. Such frames stay blank and are listed as `empty_frames` in dirsprite.json. `angle` starts the camera orbit in degrees from −Y toward +X. A model that faces −Y looks left at 90 and right at −90. For symmetric subjects `mirror:true` stores five views for eight directions. Read `source` and `mirror_x` and flip socket X and camera-normal X too.
- `camera` accepts `orthographic` or `perspective`. One fit covers every clip and view at the chosen `elevation`. Set `ortho_scale` (horizontal span) or `distance` to override it. Check for clipping after overrides.
- `size` is a square edge or [width,height]. `padding` reserves a pixel margin and atlas gutter. The normalized top-left `pivot` defaults to the ground under the middle of the model, the same point in every view.
- Cycles renders `samples` (default 16) per pixel and denoises the lit color with OpenImageDenoise (`denoise`, default true). Without denoising, glossy materials can still speckle at 16 samples. Data passes and AOVs are not denoised.
- `atlas.png` contains lit color. Optional aligned sheets include sRGB `albedo` and `emissive`, linear `ao`, `orm` (AO, roughness, metallic), object `id` (R + 256G in bytes), and transparent `shadow` for elevated views.
- Decode `normal` as RGB × 2 − 1 in `normal_space` (camera +Y up, +Z toward viewer, world or mesh tangent). `tangent` separately exposes UV-space normal detail. Read `depth` as linear 16-bit near to far using `camera.depth_range` and color alpha.
- Enable `toon:true` for banded shading or `outline:"#182430"` for a one-pixel inner edge. `pixelize:{"size":32,"colors":12}` adds a separate pixel sequence. Supply an inline palette for fixed colors.
- `dirsprite.json` maps directions and clips to atlas offsets, `frameTags`, `durations_ms`, events and folders. Use `@views/atlas.json` with `flipbook`, or feed `@views/clips/00/00/frames.json` (optionally `pixel/frames.json`) to `atlas` for one take.

## Controlled shots

```json
{"goal":"dirsprite","input":"input/model.glb","directions":1,"size":[960,640],"camera":"perspective","lens_mm":60,"sensor_width_mm":36,"hdri":"input/sky.exr","hdri_strength":0.3,"lights":[{"position":[-2,-3,2],"size":1.2,"color":[1,0.9,0.8],"power":120}],"passes":["color","shadow","id"]}
```

Supplying either `lights` or `hdri` replaces the default studio. Disk lights face the model centre. Positions are offsets in Blender world units (Z up, camera at −Y for zero angles), size is diameter, power is watts and color is linear RGB. Supply a 2:1 HDR or EXR panorama, including `@sky/environment.exr`. Use the exact-size PNGs under `clips/00/00/{frames,shadow,id}/0000.png`. Check highlight clipping on the 8-bit beauty and leave room for the shadow.

Perspective uses horizontal sensor fit. To match a focal length from camfit, set lens_mm to focal_px × sensor_width_mm / image_width_px. Optional `radial` applies r′ = r(1 + k r²) about the optical centre in focal-length units. Use a positive `eye_separation` in scene units to render parallel left and right eyes in order at each angle. Allow extra padding for both effects. The `anchors` list contains [glTF x,y,z, expected pixel x,y] records for the first pose. Read projected positions and errors per view in dirsprite.json. A same-size `silhouette` compares the first beauty alpha to reference alpha (or grayscale without alpha) at byte 128. The resulting intersection over union measures agreement with that view. No camera parameters are optimized.
