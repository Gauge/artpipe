# videodepth

Extract registered relative depth and tangent normals from PNG clips.

Read when: extracting temporally consistent relative depth maps and OpenGL tangent-space normal maps from a folder of equal-size PNG frames (such as `@clip/frames`).

## Engines and usage

Set `resolution` to a multiple of 14 and check `./art doctor --job JOB` for missing weights:

```sh
./art plan '{"goal":"videodepth","input":"$frames","resolution":280,"seed":17}' --inputs '{"frames":"output/clip/frames"}' --save clip-depth
```

- **`vda_small` (default, Video Depth Anything Small, Apache-2.0):** evaluates 32 frames together without ComfyUI for low flicker in parallax or relighting; `device: auto` uses the graphics card when free, else the processor (`clip.json` records which ran and why).
- **`da3` (ComfyUI):** flickers more on sky, white paper or blurred backgrounds, and supports `multiview: true` for 2–24 frames (omitting `engine` with `multiview: true` selects `da3` automatically; non-auto `device` is rejected).

## Output conventions

Depth uses white for near, scaled once per clip across visible pixels (DA3 matches consecutive frames to prevent brightness pumping, which removes whole-subject approach toward the camera). Normals use OpenGL convention, retain source alpha, and have no metric scale or loop constraint. Reference one frame with `@asset/depth/0000.png`.

## Review

Play normals and depth at source speed. Check silhouettes and the last-to-first transition.

Run `./art describe videodepth --full` for fields, defaults, outputs and requirements.
