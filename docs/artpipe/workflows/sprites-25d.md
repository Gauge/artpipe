---
audience: caller
covers: [tools/artpipe/sprites.py, tools/artpipe/dirsprite*.py, tools/artpipe/litsprite*.py, tools/artpipe/vid2sheet.py, tools/artpipe/atlaspack.py, tools/artpipe/pixelize.py, tools/artpipe/autotile*.py, tools/artpipe/flipbook.py, tools/artpipe/normalmap.py]
verified: 4f35f1ff4
---
# Workflows: Sprites and 2.5D
Read when: making sprites, effects or tiles

| You have | You want | Steps |
|---|---|---|
| words | an object on a transparent background | goal `sprite` (generates the picture first; inspect, then [cutout](../kinds/cutout.md)) |
| words | pixel art | goal `pixel` (generates the picture first; inspect, then [cutout](../kinds/cutout.md) and [pixelize](../kinds/pixelize.md)) |
| a flat figure, seen from the side for a walk | the figure moved by bones (2 of 4 walk and run tests usable) | [partsplit](../../../tools/artpipe/capabilities/partsplit/README.md), then [cutoutrig](../../../tools/artpipe/capabilities/cutoutrig/README.md) |
| separate PNG parts | a keyframed clip | [animate](../kinds/animate.md) |
| a 3D model | sprites from several directions | [dirsprite](../kinds/dirsprite.md); of an animated one: goal `motion` |
| a video | a sprite sheet | goal `spritesheet` ([vid2sheet](../kinds/vid2sheet.md); inspect frames, then [animqa](../kinds/animqa.md) and [atlas](../kinds/atlas.md) or [atlaspack](../kinds/atlaspack.md)) |
| one picture or a prompt | a moving sprite | goal `videosprite` generates only the clip. Supply `input` for an existing opening picture. Inspect, then use [vid2sheet](../kinds/vid2sheet.md), [animqa](../kinds/animqa.md), and packing. |
| nothing | procedural sparks, frost or bursts | goal `fx` ([particles](../kinds/particles.md)) |
| PNG frames | a uniform sheet for `animqa` or `animexport` | [atlas](../kinds/atlas.md) |
| PNG frames | a tightly packed trimmed, rotated or multi-page sheet | [atlaspack](../kinds/atlaspack.md) (chains into [flipbook](../kinds/flipbook.md); run [animqa](../kinds/animqa.md) on the frames first — `animqa` and `animexport` require a single untrimmed, unrotated sheet from `atlas` or a frame sequence) |
| a sheet | timing and coordinates for an engine | [flipbook](../kinds/flipbook.md) (works with both `atlas` and `atlaspack`), [animexport](../kinds/animexport.md) (single untrimmed, unrotated `atlas` or frame sequence) |
| two swatches | map tiles | [autotile](../kinds/autotile.md) (2 of 4 usable) |
| a cut-out | a soft flat shadow under it | [shadowproxy](../kinds/shadowproxy.md) |
| a sprite | light and depth maps | [litsprite](../kinds/litsprite.md), [normalmap](../kinds/normalmap.md) |

Every step's fields, defaults, next steps and outputs come from `./art describe KIND` and `./art route KIND`; they are not repeated here. The `sprite`, `pixel` and `videosprite` goals stop after generation so you can inspect the result before cutting out, pixelizing, tiling or packing. For template input paths, see [image briefs](images.md#pick-the-goal).

## Rules that hold for all of them
- Frames are straight RGBA. Additive light uses `additive-src-alpha`; do not multiply by alpha twice.
- Loops hold no duplicate end frame.
- Hand over `animexport.json` together with the `sheet.png` beside it, not another step's `atlas.png`. `./art bundle` takes both.
- Look at the result at game size and speed for foot slide, seams and the wrap. [animqa](../kinds/animqa.md) measures frame continuity and [dircheck](../kinds/dircheck.md) compares facing directions.
- `./art asset FILE` checks a finished `25d.json`; `./art asset --schema` prints the format ([record](../RECORDS.md#shared-25d-record)).

## Other sprite and interface tasks

| Goal or kind | Use it when |
|---|---|
| [pixelanim](../../../tools/artpipe/capabilities/pixelanim/README.md), [pairedanim](../../../tools/artpipe/capabilities/pairedanim/README.md) | Assemble pixel-animation views or time two sprite clips around shared contact points. |
| [sockettrack](../../../tools/artpipe/capabilities/sockettrack/README.md), [secmotion](../../../tools/artpipe/capabilities/secmotion/README.md), [modsprite](../../../tools/artpipe/capabilities/modsprite/README.md) | Propagate attachment points, add secondary movement, or prepare swappable parts. |
| [surfaceflow](../../../tools/artpipe/capabilities/surfaceflow/README.md), [billboardfx](../../../tools/artpipe/capabilities/billboardfx/README.md) | Make a flowing surface loop or build billboard effects from sprites. |
| [mapatlas](../../../tools/artpipe/capabilities/mapatlas/README.md), [atlasmips](../../../tools/artpipe/capabilities/atlasmips/README.md) | Pack aligned map channels or make atlas mip levels. |
| [fontatlas](../../../tools/artpipe/capabilities/fontatlas/README.md), [uikit](../../../tools/artpipe/capabilities/uikit/README.md), [accessibility](../../../tools/artpipe/capabilities/accessibility/README.md) | Pack glyphs, lay out interface art, or measure label fit, glyph coverage and contrast. |
| [litscene](../../../tools/artpipe/capabilities/litscene/README.md), [cardrig](../../../tools/artpipe/capabilities/cardrig/README.md) | Check a sprite’s lighting in a scene or render flat cards on a Blender rig. |
| [materialset](../../../tools/artpipe/capabilities/materialset/README.md), [phototile](../../../tools/artpipe/capabilities/phototile/README.md) | Try calculated material maps or extract a repeat from a photograph. Photographed bricks and boards can fail to line up. |
