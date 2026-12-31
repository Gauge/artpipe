---
audience: caller
covers: [tools/artpipe/sprites.py, tools/artpipe/dirsprite*.py, tools/artpipe/litsprite*.py, tools/artpipe/vid2sheet.py, tools/artpipe/atlaspack.py, tools/artpipe/pixelize.py, tools/artpipe/autotile*.py, tools/artpipe/flipbook.py, tools/artpipe/normalmap.py]
verified: eac92cad8
---
# Workflows: Sprites and 2.5D
Read when: making sprites, effects, tiles or packed sheets

Use `./art route KIND` and `./art describe KIND` for fields and defaults. Goals `sprite`, `pixel` and `videosprite` stop after generation so you inspect the image or clip before cutting out, pixelizing or packing ([image briefs](images.md#pick-the-goal)).

| Have -> Want | Path |
|---|---|
| Words -> cutout sprite / pixel sprite | `sprite` -> [cutout](../kinds/cutout.md); `pixel` -> [cutout](../kinds/cutout.md) -> [pixelize](../kinds/pixelize.md) |
| Side-view figure -> bone walk | [partsplit](../../../tools/artpipe/capabilities/partsplit/README.md) -> [cutoutrig](../../../tools/artpipe/capabilities/cutoutrig/README.md) (inspect foot slide) |
| PNG parts -> clip | [animate](../kinds/animate.md) |
| 3D model -> directional sprites | [dirsprite](../kinds/dirsprite.md) (animated model: goal `motion`) |
| Video / prompt -> sprite sheet | `videosprite` -> [vid2sheet](../kinds/vid2sheet.md) -> [animqa](../kinds/animqa.md) -> [atlas](../kinds/atlas.md) or [atlaspack](../kinds/atlaspack.md) (or goal `spritesheet`) |
| Procedural effects | goal `fx` ([particles](../kinds/particles.md)) |
| PNG frames -> uniform or packed sheet | [atlas](../kinds/atlas.md) for uniform frames or [atlaspack](../kinds/atlaspack.md) for trimming, rotation or multiple pages. `animqa` needs the source metadata, companion pages and equal-size source canvases for packed sheets. |
| Sheet -> engine metadata | [flipbook](../kinds/flipbook.md) or [animexport](../kinds/animexport.md). Both accept plain sheets and packed sheets with source metadata and companion pages. |
| Swatches -> tiles / lighting / shadow | [autotile](../kinds/autotile.md), [litsprite](../kinds/litsprite.md), [normalmap](../kinds/normalmap.md), [shadowproxy](../kinds/shadowproxy.md) |

## Shared rules

- Frames are straight RGBA; additive light uses `additive-src-alpha` (never premultiply twice); loops omit a duplicate closing frame.
- Deliver `animexport.json` with its sibling `sheet.png` (via `./art bundle`), never another step's `atlas.png`.
- Inspect at display size and playback speed ([animqa](../kinds/animqa.md), [dircheck](../kinds/dircheck.md)). Validate `25d.json` with `./art asset FILE` (`./art asset --schema`; [2.5D record](../RECORDS.md#shared-25d-record)).

## Related capabilities

- **Motion & modular parts:** [pixelanim](../../../tools/artpipe/capabilities/pixelanim/README.md), [pairedanim](../../../tools/artpipe/capabilities/pairedanim/README.md), [sockettrack](../../../tools/artpipe/capabilities/sockettrack/README.md), [secmotion](../../../tools/artpipe/capabilities/secmotion/README.md), [modsprite](../../../tools/artpipe/capabilities/modsprite/README.md).
- **FX, atlases & UI:** [surfaceflow](../../../tools/artpipe/capabilities/surfaceflow/README.md), [billboardfx](../../../tools/artpipe/capabilities/billboardfx/README.md), [mapatlas](../../../tools/artpipe/capabilities/mapatlas/README.md), [atlasmips](../../../tools/artpipe/capabilities/atlasmips/README.md), [fontatlas](../../../tools/artpipe/capabilities/fontatlas/README.md), [uikit](../../../tools/artpipe/capabilities/uikit/README.md), [accessibility](../../../tools/artpipe/capabilities/accessibility/README.md).
- **2.5D scenes & materials:** [litscene](../../../tools/artpipe/capabilities/litscene/README.md), [cardrig](../../../tools/artpipe/capabilities/cardrig/README.md), [materialset](../../../tools/artpipe/capabilities/materialset/README.md), [phototile](../../../tools/artpipe/capabilities/phototile/README.md).
