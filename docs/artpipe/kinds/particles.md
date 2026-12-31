---
audience: caller
covers: [tools/artpipe/sprites.py, tools/artpipe/vfx3d*.py]
verified: 4f35f1ff4
---
# particles and fx: animated effect sheets
Read when: making sparks, embers, frost, bursts, fire, smoke or explosions

The `fx` goal packs either engine for you: `particles` (default, on the processor: `motes`, `embers`, `burst`, `frost`) or `vfx3d` (Blender: `smoke`, `fire`, `explosion`, `magic_ring`, `sparks`). For Blender smoke or fire, see [Blender effects](flipbook.md#blender-vfx-flipbooks).

```sh
./art make particles '{"effect":"burst","palette":["#6638bd","#f69536","#fff7b6"],"count":24,"amount":72,"fps":30,"size":[256,256],"columns":6,"loop":false,"seed":117}'
```

- Choose `effect` from `motes` (default), `embers`, `burst`, or `frost` (`preset` is a deprecated alias). `motes`, `embers`, and `frost` cycle by staggering particle lifetimes; `burst` is a one-shot shock front with drag and gravity. `loop` only controls playback metadata. It defaults to `true`, for the one-shot `burst` to `false`.
- Supply a three-color hex `palette` (`[halo, body, core]`) or a single `#rrggbb` tint `color` (mutually exclusive). Without either, every effect uses the neutral grey-to-white ramp `["#666666", "#bfbfbf", "#ffffff"]` meant for tinting.
- Tune `count` (frames, default `24`), `amount` (particles, default `32`), `fps` (default `24`), `seed`, and positive `intensity`/`radius` (default `1`). Run `./art describe particles --full` for all defaults and per-effect simulation facts.
- Frames are straight RGBA (`blend` is `additive-src-alpha`). For additive light, blend `destination.rgb + sprite.rgb * sprite.a` (do not multiply alpha twice) and inspect over both dark and light backgrounds.

A burst fades early, so the final frames can look empty.
