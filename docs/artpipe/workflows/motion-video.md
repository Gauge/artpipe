---
audience: caller
covers: [tools/artpipe/video.py, tools/artpipe/interpolate.py, tools/artpipe/motions.py, tools/artpipe/rife_worker.py, tools/artpipe/install_rife.py, tools/artpipe/capabilities/guidedvideo/, tools/artpipe/capabilities/videofill/, tools/artpipe/capabilities/videocut/, tools/artpipe/capabilities/videodepth/, tools/artpipe/capabilities/videoexport/, tools/artpipe/capabilities/videoupscale/]
verified: 7752c897f
---
# Workflows: Motion and video
Read when: generating, editing, smoothing or exporting a video clip

Run `./art describe KIND` and `./art route KIND` for fields, defaults and outputs. Use `./art route chain_video` for a full clip from words to export, or `./art route chain_moving_picture` for a layered illustration with lighting and drift.

## Choose a workflow

- **Short clip from words or first frame:** [video](../kinds/video.md).
- **Clip following keyframes, mask or track:** [guidedvideo](../kinds/guidedvideo.md) ([capability guide](../../../tools/artpipe/capabilities/guidedvideo/README.md)).
- **Remove, replace or extend a clip:** [segment](../../../tools/artpipe/capabilities/segment/README.md) with `track`, then [videofill](../../../tools/artpipe/capabilities/videofill/README.md).
- **Enlarge, smooth or extract depth:** [videoupscale](../../../tools/artpipe/capabilities/videoupscale/README.md), [interpolate](../kinds/interpolate.md), [videodepth](../../../tools/artpipe/capabilities/videodepth/README.md).
- **Cut, join, retime or export with sound and captions:** [videocut](../../../tools/artpipe/capabilities/videocut/README.md), [subtitles](../kinds/subtitles.md), [videoexport](../../../tools/artpipe/capabilities/videoexport/README.md).
- **Contact sounds or talking faces:** [videofoley](../../../tools/artpipe/capabilities/videofoley/README.md), [lipsync](../../../tools/artpipe/capabilities/lipsync/README.md), [faceanim](../../../tools/artpipe/capabilities/faceanim/README.md).
- **3D motion and layered rigs:** [textmotion](../../../tools/artpipe/capabilities/textmotion/README.md), [mocap](../../../tools/artpipe/capabilities/mocap/README.md), [retarget](../kinds/retarget.md), [motionlayer](../../../tools/artpipe/capabilities/motionlayer/README.md), [clothbake](../../../tools/artpipe/capabilities/clothbake/README.md), [fracture](../../../tools/artpipe/capabilities/fracture/README.md), [turn3d](../TURN3D.md), [cardrig](../../../tools/artpipe/capabilities/cardrig/README.md), [vat](../../../tools/artpipe/capabilities/vat/README.md).

## Shared rules

- `@clip` is the MP4; `@clip/frames` holds lossless Portable Network Graphics (PNG) frames. Chain `@clip/frames` (or `@clip/frames.json`), not the MP4.
- `video` and `guidedvideo` require width and height in multiples of 32 and `4n + 1` frames (`5, 9, 13, ...`).
- `video`, `guidedvideo`, generative `videofill` and `videoupscale` need ComfyUI; `interpolate` needs `./art setup --tools --stage rife`. Check `./art doctor` for missing requirements.
- Watch clips at playback speed; single stills hide flicker and loop jumps.
