---
audience: caller
covers: [tools/artpipe/video.py, tools/artpipe/interpolate.py, tools/artpipe/motions.py, tools/artpipe/rife_worker.py, tools/artpipe/install_rife.py, tools/artpipe/capabilities/guidedvideo/, tools/artpipe/capabilities/videofill/, tools/artpipe/capabilities/videocut/, tools/artpipe/capabilities/videodepth/, tools/artpipe/capabilities/videoexport/, tools/artpipe/capabilities/videoupscale/]
verified: 4f35f1ff4
---
# Workflows: Motion and video
Read when: making or changing a clip

| You have | You want | Steps |
|---|---|---|
| words or a first picture | a short clip | [video](../kinds/video.md) |
| key pictures, a mask or a track | a clip that follows them | [guidedvideo](../kinds/guidedvideo.md) ([full contract](../../../tools/artpipe/capabilities/guidedvideo/README.md)) |
| a clip | something removed or replaced, or a wider picture | [segment](../../../tools/artpipe/capabilities/segment/README.md) with `track`, then [videofill](../../../tools/artpipe/capabilities/videofill/README.md) |
| a clip | larger, smoother, or with depth maps | [videoupscale](../../../tools/artpipe/capabilities/videoupscale/README.md), [interpolate](../kinds/interpolate.md), [videodepth](../../../tools/artpipe/capabilities/videodepth/README.md) |
| clips | trimmed, joined, faster, reversed | [videocut](../../../tools/artpipe/capabilities/videocut/README.md) |
| a clip and a soundtrack | MP4 or WebM with sound and subtitles | [videoexport](../../../tools/artpipe/capabilities/videoexport/README.md) |
| a clip | sounds on its contacts | [videofoley](../../../tools/artpipe/capabilities/videofoley/README.md) |
| speech and a face or 3D head | timed mouth shapes and talking head clips | [lipsync](../../../tools/artpipe/capabilities/lipsync/README.md), [faceanim](../../../tools/artpipe/capabilities/faceanim/README.md) |
| a sentence or a film of a person | motion on a rigged model | [textmotion](../../../tools/artpipe/capabilities/textmotion/README.md), [mocap](../../../tools/artpipe/capabilities/mocap/README.md) |
| a rigged model | library motion, layered clips, fabric or breakage | [retarget](../kinds/retarget.md), [motionlayer](../../../tools/artpipe/capabilities/motionlayer/README.md), [clothbake](../../../tools/artpipe/capabilities/clothbake/README.md), [fracture](../../../tools/artpipe/capabilities/fracture/README.md) |
| a flat figure, strokes or static GLB sequence | slight 3D turns, card armature or vertex animation textures | [turn3d](../TURN3D.md), [cardrig](../../../tools/artpipe/capabilities/cardrig/README.md), [vat](../../../tools/artpipe/capabilities/vat/README.md) |

Every step's fields, defaults and outputs come from `./art describe KIND` and `./art route KIND`; they are not repeated here. `./art route chain_video` runs a whole clip from words to export, `./art route chain_moving_picture` an illustration with light and drift.

## Rules that hold for all of them
- `@clip` is the MP4, `@clip/frames` the lossless pictures. Chain the frames, not the MP4.
- `video` and `guidedvideo` take sizes in multiples of 32 and 5, 9, 13, ... (`4n + 1`) frames.
- `video`, `guidedvideo`, `videofill` (when generating) and `videoupscale` need ComfyUI; `interpolate` needs its own install (`./art setup --tools --stage rife`), and `./art doctor` names what is missing.
- Play the clip at speed: a single frame does not show flicker or a jump at the loop.
