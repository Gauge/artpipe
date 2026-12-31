# videoupscale

Enlarge a clip with Real-ESRGAN and motion-aligned detail.

Read when: enlarging a video clip or PNG frame sequence by 2x to 4x with pinned Real-ESRGAN x4plus (BSD-3-Clause) and motion-aligned detail via ComfyUI.

## Usage and outputs

Supply `input` as MP4, WebM, `frames.json` or up to 240 naturally sorted PNGs (`fps` overrides source rate; PNG folders default to `playback.json` or 24 fps). Set `scale` (2–4, default 2), `stability` (0–1, default 0.45, blending fine detail only where colour and round-trip motion agree) and `frame_batch` (1–4, frames per graphics-card ticket):

```sh
./art plan '{"goal":"videoupscale","input":"$clip","scale":2,"seed":17}' --inputs '{"clip":"output/clip/frames.json"}' --save enlarge-clip
./art doctor --job enlarge-clip
```

Reference `@id` for `video.mp4` (composites transparency onto black, pads odd dimensions and copies source audio packets) or `@id/frames` and `@id/frames.json` for straight-alpha PNGs (no audio on PNG-only inputs).

## Review

Compare at source playback speed and output size. Watch for fine lines shimmering, double edges and scene-cut bleed.

Run `./art describe videoupscale --full` for fields, defaults, outputs and requirements.

## Known issues

- Fast motion, repeated patterns, fine compression noise and hard cuts can defeat matching. Stability has no loop closure pass.
- Source sides must be 8–2048 px and output is limited to 4096 px per side and 8.85 MP. Process longer clips in sections.
- Output uses constant frame rate and omits HDR metadata.
- Stair-stepping and edge halos already present in the source clip can carry through into the enlarged output.
