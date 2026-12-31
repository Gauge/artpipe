# guidedvideo

Guide Wan with key images, a masked reference or an aligned PNG track.

Read when: generating a Wan clip guided by opening/closing keyframes, a repeated reference, a grayscale mask or an aligned PNG track.

## Engines, inputs and sizing

Supply `prompt` and at least one of `first`, `last`, `reference` or `track` (one naturally sorted PNG per frame, including any closing key). Use `size` (`full` default, `small` for 8 GB cards) or `width` and `height` (multiples of 32) and `4n + 1` frames; images are centre-cropped, and `first`/`last` are restored after decoding. Check weight terms with `./art licenses` or `./art models`.

```sh
./art plan '{"goal":"guidedvideo","first":"$image","prompt":"The pennant waves in a breeze","loop":true,"seed":17}' --inputs '{"image":"input/still.png"}' --save guided-clip
./art doctor --job guided-clip
```

- **`ti2v` (default, 5B):** uses full noise (`denoise: 1`) with keys, or `denoise: 0.8` with `track`/`reference` (lower follows closer; pose lines can bleed; `<1` with keys nearly freezes motion). Rejects `mask` — use `videofill` with `mask_input` for masked repair.
- **`vace` (1.3B) and `vace14` (14B, cast to FP8 E4M3FN):** native reference, control (`strength` default 1) and mask conditioning.
- **`a14b` (Wan 2.2 I2V A14B):** choose for camera moves; accepts `first`/`reference` and/or `last` with post-decode `mask` only, at least 2 steps and default `weight_dtype` (rejects `track`, `denoise`, `strength`).

## Masks, loops and grain

A grayscale `mask` edits white and restores guide pixels in black on interior frames. `loop: true` closes on the opening key and drops the final sample (`wrap.json` reports wrap differences; on `ti2v` it often leaves subjects nearly motionless). Optional `grain_patches` (`[x,y,width,height]`, ≥16x16 on the first fitted guide) and `grain_correlation` (0 fresh per frame, 1 fixed) match luminance grain (`grain.json`). Chain `@id/frames` or `@id` (`frames.json`).

## Review

Check wrap, transitions into locked frames, motion and guide bleed at the requested fps.

Run `./art describe guidedvideo --full` for fields, defaults, outputs and requirements.

## Known issues

- Below 832 x 480, output can break into blocks and brightness can drift.
- On ti2v, loop:true often leaves the subject nearly motionless, and slow camera moves can stall (use engine a14b for camera moves).
- Masked VACE edits can show a pale oval boundary, faint halos or dark streaks; TI2V can introduce coloured blocks on complex scenes.
- Fast pose changes can add extra limbs or distort faces before the closing key.
