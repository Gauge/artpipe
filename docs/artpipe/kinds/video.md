---
audience: caller
covers: [tools/artpipe/video.py, tools/artpipe/video_clip.py, tools/artpipe/film_subject.py, tools/artpipe/film_encode.py]
verified: 7752c897f
---
# video: a short clip from words or a picture
Read when: generating a clip with Wan

Fields, defaults and timing estimates: `./art describe video` and `./art route video`. Check `./art models wan` and `./art doctor --job workflows/artpipe/video.json` for pinned Wan 2.2 TI2V-5B weights (18.145 GB), or run `./art run workflows/artpipe/video.json`.

## Start from a picture or words

A `goal: "video"` brief selects `start`:

- `picture` (default): generates an opening picture (`@ID_picture`) using the model and settings you supply in `picture` (`./art route image`), then films it. Subject and style hold better; describe the starting pose in `picture.prompt` or it reuses the clip prompt.
- `words`: films straight from text when motion matters more than look.

```sh
./art plan '{"goal":"video","prompt":"A stork takes off from a chimney to the right. Steady camera.","picture":{"engine":"klein","steps":12,"sampler":"euler","scheduler":"normal"},"frames":33,"seed":17}'
```

When only motion fails, keep the picture and pass it as `input` (centre-cropped, no alpha) with a new seed, a fuller background or `engine: "a14b"`. Supplying `input` or using a raw `kind: "video"` step inside `steps` generates no opening picture.

## Size, length and engines

Without `width`/`height` or `input`, a `goal: "video"` brief uses the engine's trained size (`1280x704` for `ti2v`, `832x480` for `vace`, `vace14`, `a14b`). A raw `kind: "video"` step defaults to `640x352` (`frames: 17`, `fps: 24`): text-to-video below `work_pixels` (901,120 for `ti2v`, 399,360 for others; `0` disables scaling) samples near trained area and downscales to avoid banding, while steps with `input` keep explicit dimensions unless `work_pixels` is set.

Use multiples of 32 for width/height, `4n + 1` frames in `5..16381`, and a pinned `seed`. Wan trains on ~5 s clips (~81 frames at 16 fps or 121 at 24 fps); longer single passes drift and cost more memory. For a 10 s clip at natural speed with sound, generate two 121-frame clips at 24 fps starting the second from `@shot1/frames/0120.png`, join `@shot1/frames.json` and `@shot2/frames.json` with `videocut` (`end: 5` each, 240 frames), and mux 10 s audio with `videoexport` (`align: "trim"`). Generating 121 frames at 12 fps and doubling with `interpolate` (`multiplier: 2`) plays motion at half speed.

Keep default `weight_dtype` (`fp8_e4m3fn` can cause severe colour artifacts at small sizes). `negative` is empty unless set; Wan's published Chinese default negative prompt below (unmeasured in Artpipe) filters out overexposure, blur, subtitles, malformed limbs, strong colours, still pictures, crowded backgrounds and walking backwards—omit any phrase your clip needs:

`色调艳丽，过曝，静态，细节模糊不清，字幕，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走`

- `ti2v` (default, 5B): only engine accepting custom model profiles.
- `vace` (1.3B) and `vace14` (14B, always cast to FP8 E4M3FN): condition first frames via control frames and see masks during generation.
- `a14b` (Wan 2.2 dual-expert, scaled FP8): selects text-to-video or image-to-video pairs automatically; requires at least 2 steps, 15 to 16 GB of card memory at 832 × 480 and system memory for offload.

Use [guidedvideo](../../../tools/artpipe/capabilities/guidedvideo/README.md) for two keyframes, loops or masks. Chain `@clip` (MP4), `@clip/frames` (lossless PNGs) or `@clip/frames.json` (timing for `interpolate`/`atlas`). Goal `videosprite` generates only the clip; inspect silhouette drift and foot contact before running `vid2sheet`, `atlas`/`atlaspack` and `flipbook`:

```sh
./art plan '{"goal":"videosprite","input":"input/character.png","prompt":"The character nods. Fixed camera.","width":448,"height":672,"frames":25,"fps":12,"seed":17}'
```

## Subject check and multi-card runs

Each clip is compared against its first frame on the processor using DINOv3 (`./art install --component dinov3.vit-l`, DINOv3 License). If the subject collapses, the step retries up to `retries` times (default 1, range 0–4; each retry costs a full clip) and keeps the best take (`subject.json` records scores); with `retries: 0` the clip is still checked and any problem goes to `warnings` without starting another run. Without DINOv3 weights, the clip stays unchecked. Subjects leaving the frame or turning round until the other side shows do not count as collapse, and extra limbs are not caught. Ask for one simple motion; wheels, bells and thin edges can warp.

To run two clips on two cards, plan and check each job on its card (shared system memory can still serialize runs; see [two-card setup](../SETUP.md#two-nvidia-cards)):

```sh
ARTPIPE_GPU_DEVICE=cuda:0 ./art plan video-a.json && ARTPIPE_GPU_DEVICE=cuda:0 ./art doctor --job video-a.json
ARTPIPE_GPU_DEVICE=cuda:1 ./art plan video-b.json && ARTPIPE_GPU_DEVICE=cuda:1 ./art doctor --job video-b.json
```
