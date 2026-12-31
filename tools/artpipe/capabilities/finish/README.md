# finish

Sharpening, grain and colour of a picture on the processor. A strength you do not name does nothing.

Read when: applying final CPU tone, sharpening or film grain adjustments after all repairs and resizing. See [how a picture is made](../../../../docs/artpipe/workflows/how-a-picture-is-made.md).

## Usage and order

Resize to final delivery size first (`sharpen_radius` and `grain_size` are measured in output pixels) and run `finish` last, since any later generation pass can overwrite it. Unset strengths leave pixels untouched.

```sh
./art plan '{"goal":"finish","input":"input/final.png","sharpen":0.4,"saturation":0.05,"seed":17}' --save final-polish
./art doctor --job final-polish
```

Operations run in a fixed order on 8-bit RGB while preserving alpha (`alpha_kept`): `exposure` (stops), `warmth`, `contrast`, `saturation`, `sharpen` (`sharpen_radius`), and seeded `grain` (`grain_size`, optional `grain_colour: true`). Sharpening and grey grain adjust brightness only to avoid coloured fringes.

Inspect `finished.png` and `finish.json` (applied adjustments, mean change and pure-black/pure-white clipping shares before and after — lower `exposure` if clipping rises).

## Review

Compare with the picture before at 100 %: bright rims along edges, lost shadows and lights, skin colour and grain that looks like dirt.

Run `./art describe finish --full` for fields, defaults, outputs and requirements.
