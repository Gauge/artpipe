# turn3d

Turn a flat-lit figure, or its head, a little left, right, up or down in 3D while it keeps its painted look. Writes frames and a mesh with yaw and pitch sliders.

Read when: turning a flat-lit figure or its parts (such as `head`) slightly in 3D on the processor to produce animated frames and a morph-target mesh. See [TURN3D.md](../../../../docs/artpipe/TURN3D.md) for the short overview.

## Generate turns and mesh

Pass `bundle` (`flatlit.json` from [light_split](../light_split/README.md)) and **either** `path` (looping clip) **or** `angles` (list of `[yaw, pitch]` or `[yaw, pitch, camera_yaw, camera_pitch]` in degrees; never both). Pass `parts` (`elements.json` from [partsplit](../partsplit/README.md) with sibling `tree.json`) for cleaner joint turns than the bundle's own layers.

```sh
# Looping clip turning the head
./art plan '{"steps":[{"id":"turn","kind":"turn3d","bundle":"@RUN_LIT:lit/flatlit.json","parts":"@RUN_SPLIT:split/elements.json","turn":"head","path":{"yaw":15,"pitch":5,"camera":2,"seconds":4,"fps":24}}]}' --save turn-head
# Still poses for the whole figure
./art plan '{"steps":[{"id":"turn","kind":"turn3d","bundle":"@RUN_LIT:lit/flatlit.json","angles":[[-15,0],[15,5]]}]}' --save turn-stills
```

- **Angle bounds and quality:** `|yaw + camera_yaw| <= 45` and `|pitch + camera_pitch| <= 30` (hard validation limits). Whole figures hold up to about 20–25° yaw and 10° pitch; a head turning over loose hair shows generated fill from about 15°. `path` requires integer `fps` in `1..120` and `2..1200` total frames (defaults: `yaw: 20`, `pitch: 5`, `camera: 2`, `seconds: 4`, `fps: 24`).
- **Parts and lighting:** set `turn` to `"all"` or comma-separated part names (`follow` `0..1`, default `0.3`, shares yaw and half-pitch with the rest of the figure). Set `relight: true` (default) and optional `light` `[x, y, z]` to keep lighting fixed as the surface turns. Override part layering with back-to-front `order`, or pick `figure` when the bundle holds multiple groups.
- **Hidden paint and mesh:** hidden pixels use the bundle's layers when present, otherwise nearby colours; run [layerfill](../layerfill/README.md) with `reach` at least `uncovered_px` in `turn.json`. `mesh: true` (default) writes `mesh/turn.glb` (`yaw`, `pitch`, and `yaw_pitch` = product of both; sliders follow `sin(angle)/sin(range)`) and `mesh/mesh.json` (3×3 keyforms). Runs on the processor using Depth Anything V2 Small (Apache-2.0) unless `depth` is supplied.

## Review

Play the frames, do not only look at stills. Check the eyes, the outline, and what opens beside the face, under the chin and behind the figure. turn.json uncovered_px lists how many pixels each turn opens behind each part.

Run `./art describe turn3d --full` for fields, defaults, outputs and requirements.
