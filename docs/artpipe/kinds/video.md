---
audience: caller
covers: [tools/artpipe/video.py, tools/artpipe/video_clip.py, tools/artpipe/film_subject.py, tools/artpipe/film_encode.py]
verified: 4f35f1ff4
---
# video: a short clip from words or a picture
Read when: generating a clip with Wan

Fields and defaults: `./art describe video`.

A brief has one choice, `start`:

- `picture` (default): generates a picture from your words, then films it. Name its model and settings in `picture`: `./art route image` lists them. The subject and the style hold better, and a wrong picture shows after seconds. The picture is an output of its own, `@ID_picture`. Describe the pose before the movement in `picture`, for example `"picture":{"prompt":"A stork crouches on a chimney, wings half open"}`. Without it the picture gets the words of the film.
- `words`: films straight from the words. Choose it when the movement matters more than the look.

```sh
./art plan '{"goal":"video","prompt":"A stork takes off from a chimney to the right. Steady camera.","picture":{"engine":"klein","steps":12,"sampler":"euler","scheduler":"normal"},"frames":33,"seed":17}'
```

If the picture is wrong, change the words or the seed. If only the movement is wrong or the subject falls apart, keep the picture and pass it as `input` with a new seed, a fuller scene background, or `engine: "a14b"`. With `input` no picture is generated first. A plain `video` step in a steps job is one film and generates no picture.
Without `width` and `height`, a `goal: "video"` brief without `input` is generated, filmed and delivered at the size the engine was trained at: 1280 × 704 for `ti2v`, 832 × 480 for `vace`, `vace14` and `a14b`. A raw `kind: "video"` step inside `steps` defaults to 640 × 352 (`frames: 17`, `fps: 24`): text-to-video below `work_pixels` still samples near the trained area and scales the frames down, whereas a step with `input` keeps its explicit `width × height` unless `work_pixels` is set, so pass `width` and `height` matching `input` or the engine's trained size.

Check `./art models wan` and `./art doctor --job workflows/artpipe/video.json` for the three pinned Wan 2.2 TI2V-5B files (18.145 GB).
Run `./art run workflows/artpipe/video.json` for a picture and its film. Supply `input` to condition the first frame (center crop to aspect, no alpha).
Use `width` and `height` in multiples of 32, `frames` of `4n + 1` in `5..16381` (5, 9, 13, …) and a fixed `seed`. Wan models are trained on ~5 s clips (about 81 frames at 16 fps or 121 frames at 24 fps); longer single passes cost proportionally more memory and drift. For a 10 s film at natural speed with sound, generate two 121-frame shots at 24 fps, start the second from `@shot1/frames/0120.png`, join `@shot1/frames.json` and `@shot2/frames.json` with `videocut` (`end: 5` per shot, 120 + 120 = 240 frames), and mux a 10 s audio track with `videoexport` (`align: "trim"`). Generating 121 frames at 12 fps and doubling to 24 fps with `interpolate` (`multiplier: 2`, 241 frames) stretches ~5 s of motion across 10 s and plays the motion at half speed. Start with default precision. Optional `weight_dtype: "fp8_e4m3fn"` casts at load and can introduce severe color artifacts at small sizes. In steps, text-to-video smaller than `work_pixels` (default 901120, the 1280 × 704 that `ti2v` was trained at; 399360 for the other engines) samples at about that area and downscales the frames. Below its training size Wan gives lumps and bands. The full size takes about three times as long as a quarter of it. Set `work_pixels` to 0 to sample at the requested size. Steps with `input` keep their size unless `work_pixels` is set.
`negative` is empty unless you set it. The makers of Wan publish a text for it, here without its words against styles, artwork and paintings. It is not measured in Artpipe. It asks for less overexposure, blur, subtitles and malformed limbs, and also works against strong colours, still pictures, crowded backgrounds and walking backwards, so leave out what your clip should show:
`色调艳丽，过曝，静态，细节模糊不清，字幕，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走`
The default `engine` is `ti2v` (5B). Choose `vace` (1.3B), `vace14` (14B) or `a14b` (Wan 2.2 dual expert) for a separate set of weights. All three share the Wan 2.1 VAE and the pinned UMT5. The VACE engines condition the opening image through control frames. The `vace14` loader always casts the FP16 file to FP8 E4M3FN. A14B selects the T2V pair for text and the I2V pair for an image. Its scaled FP8 experts run in sequence with default weight dtype. Allow system RAM for offload and use at least two steps. Only TI2V accepts a custom model profile.
Use [guidedvideo](../../../tools/artpipe/capabilities/guidedvideo/README.md) for two keys, a loop or a mask. A14B supports key images and post-decode compositing. VACE also sees the mask during generation.
Use `@clip` for the MP4, `@clip/frames` for lossless PNGs or `@clip/frames.json` to pass timing to `interpolate` or `atlas`.
The `videosprite` goal makes only the clip. Look at silhouette drift and foot contact at game size, then run `vid2sheet`, `atlas` or `atlaspack` (trimmed pages) and `flipbook`.

```sh
./art plan '{"goal":"videosprite","input":"input/character.png","prompt":"The character nods. Fixed camera.","width":448,"height":672,"frames":25,"fps":12,"seed":17}'
```

Every film is compared with its own first frame. When the subject falls apart, the film is generated once more with the next seed and the better take stays. The result names the frame and the seeds, `subject.json` in the step has the numbers. `retries` (default 1, 0 to 4) sets how many more seeds get a try, each costs a full film. With 0 the film is still checked. A subject that turns round or leaves the picture does not count. A subject that only grows an extra limb is not seen. The check takes about 10 s on the processor and needs the DINOv3 weights that `mesh` uses (DINOv3 License, `./art install --component dinov3.vit-l`). Without them the film stays and the result says that it was not checked. The upper time in a plan counts every retry.

Ask for one simple motion. Generated clips can show little motion or hard edges; wheels, bells and thin edges warp, and small subjects drift.

On a 16 GB card, 33 frames take about 1–1.5 min with `ti2v` (or about 3 min with `a14b` at 832 × 480, using 15–16 GB VRAM). On an 8 GB card with ~23 GB system RAM, 17 frames at 1280 × 704 take about 3 min. Starting from a picture generally holds the subject and style better; starting straight from words can give freer motion.

## Plan two videos on two cards

Save separate video briefs as `video-a.json` and `video-b.json`. Plan and check each on the card it will use.

```sh
ARTPIPE_GPU_DEVICE=cuda:0 ./art plan video-a.json
ARTPIPE_GPU_DEVICE=cuda:0 ./art doctor --job video-a.json
ARTPIPE_GPU_DEVICE=cuda:1 ./art plan video-b.json
ARTPIPE_GPU_DEVICE=cuda:1 ./art doctor --job video-b.json
```

Check `timing.device` and each step's `runnability`. These checks assess one job at a time. Shared RAM can still make the jobs take turns. See [two-card setup](../SETUP.md#two-nvidia-cards).
