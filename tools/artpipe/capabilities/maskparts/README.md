# maskparts

Track boxed parts with SAM 2.1 Hiera and optionally inpaint joint margins.

Read when: tracking boxed body/object parts across equal-size PNG frames with SAM 2.1 Hiera (Apache-2.0, CPU) and optionally inpainting joint margins.

## Usage

Supply `input` (still or sorted PNG folder) and `parts` mapping lowercase IDs to `{box: [left, top, right, bottom]}` in pixels (add `joint`, `margin >= 1` and `prompt` together to inpaint hidden joint margins via ComfyUI `sdxl` or non-commercial `anime`).

```sh
./art plan '{"goal":"maskparts","input":"input/frames","parts":{"arm":{"box":[128,89,207,186],"joint":[116,91,153,133],"margin":12,"prompt":"continuous teal sleeve"},"body":{"box":[56,38,151,203]}}}' --save track-parts
./art doctor --job track-parts
```

- Keep each `joint` box inside the figure outline so margins do not pull backdrop colour; box distinct materials separately (e.g. sleeve vs bare hand) or add `corrections` with `correction_frames` (and `correction_parts` for multiple parts; white foreground, black background, transparent unchanged).
- Tracking runs on CPU (`segmenter: "small"` default, or `"tiny"`); only joint fills need ComfyUI. Writes `tracks.json`, `masks/NAME-NNNN.png`, straight-RGBA `layers/NAME-NNNN.png`, `matte-preview/` and `matte.json`.

## Review

Compare bounds, joint texture and lost parts across frames.

Run `./art describe maskparts --full` for fields, defaults, outputs and requirements.

## Known issues

- Transparent lenses or glass regions can be missed or leave dark patches/halos; supply corrections around occlusions and inspect matte-preview/.
