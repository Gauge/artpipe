---
audience: caller
covers: [tools/artpipe/sprites.py, tools/artpipe/atlaspack.py]
verified: eac92cad8
---
# atlas: frames packed on a grid
Read when: packing frames, or reading atlas.json

For trimmed frames and several pages use [atlaspack](atlaspack.md). Fields: `./art describe atlas`.

```sh
./art make atlas '{"input":"path/to/frames","fps":12,"pivot":[0.5,1]}'
```

- Supply either `input` (a directory of naturally sorted PNGs such as `"@rig/frames"` or a `vid2sheet` manifest) or `frames` (ordered path list). Set `preview: false` to skip `preview.webp`.
- `frames[i].frame` uses top-left pixel coordinates (`x, y, w, h`, exclusive right/bottom). `duration` is integer milliseconds (`durations_ms` overrides uniform timing).
- Keep `playback.json` inside cutoutrig frame directories and litsprite map directories. Both atlas packers inherit fps, loop, normalized pivot, `pixels_per_unit` and socket samples from this file. Explicit sheet options take precedence.
- The default atlas places each sprite by `pivot` in equal-size frame cells (`sourceOffset` stays zero), while requesting `texturepacker` uses each sprite’s original dimensions for its frame rectangle.
- `padding` (default `2`) extrudes edge texels outside each frame rect. Use clamp sampling, check mipmap bleed and GPU texture size limits, and chain `@id/atlas.json` into `flipbook` for normalized engine UVs ([FLIPBOOK.md](flipbook.md)).
