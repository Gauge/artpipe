---
audience: caller
covers: [tools/artpipe/sprites.py, tools/artpipe/compose.py, tools/artpipe/raster_layers.py]
verified: 3134dfa20
---
# layers: an editable OpenRaster stack
Read when: exchanging layers with GIMP or Krita

To split one picture into layers use [layerise](../../../tools/artpipe/capabilities/layerise/README.md) ([guide](../LAYERS.md)); to merge pictures use [compose](../../../tools/artpipe/capabilities/compose/README.md). Use [transform](../../../tools/artpipe/capabilities/transform/README.md) to scale or reposition a raster before stacking.

1. Pack `layers` back to front (paths or `{input, name, at, opacity, visible}`; optional `size: [w, h]`) into `layers.ora`. [shadowproxy](shadowproxy.md) makes the flat shadow to lay under a cut-out.
2. Edit in GIMP and keep an editable `.xcf` under the project. For `repair` with `mode=inpaint`, export an opaque matching grayscale mask (white = repaint, black = preserve).
3. Set layer `blend` to `normal`, `multiply` or `screen`. Set `groups` to an outer-to-inner path such as `["Scene","Sky"]`. Consecutive rows with a shared prefix form a visible isolated stack. Bake filters, group effects and unsupported blends in a copy before exchange.
4. Unpack via `./art make layers '{"input":"path/to/edited.ora"}'` to numbered PNGs + sibling `layout.json`; repack with `{"kind":"layers","input":"@split/layout.json"}`. Pass `indexed` to export shared-palette PNG cels (see `./art describe layers`). Keep identical full-canvas bounds when feeding layers to `parallax`.

A layer may include `mask` pointing to a matching grayscale PNG. White keeps the original opacity. Artpipe stores the editable mask and original pixels in an ORA extension and writes a masked raster for other editors. External editors may discard the extension. Keep the original ORA. Unpacking rebuilds `composite.png` and records offsets and maximum per-channel difference from the embedded merge in `roundtrip.json`. Missing merged previews yield a null comparison.
