# layerexport

Export a layer set as PSD, ORA, a full-canvas PNG stack and trimmed parts with positions and pivot hints.

Read when: exporting a finished layer set to Photoshop (PSD), OpenRaster (ORA), a PNG stack, trimmed parts, Spine 4.2 or DragonBones 5.5. Follow the [scene guide](../../../../docs/artpipe/LAYERS.md) for creating the layer set.

## Export formats

Supply `layerset` (`layerset.json`) and a nonempty `formats` list from `png`, `psd`, `ora`, `parts`, `spine`, `dragonbones` (default: `png`, `psd`, `ora`, `parts`).

```sh
./art plan '{"steps":[{"id":"exp","kind":"layerexport","layerset":"@RUN:scene/layerset.json","formats":["psd","parts"],"verify":true}]}' --save export-layers
```

- Names, groups, draw order, blends (`Normal`, `Multiply`, `Add`, `Screen`) and hidden faces are preserved. Sibling `tree.json` and `masks/` are written beside PSD and ORA when present.
- `parts_export/parts.json` records each trimmed part's canvas position, size, draw order, group, blend, pivot (`tree.json` joint or optional `pivots` override / `keypoints.json`), and tree metadata (`pad` sets transparent trim margin `0..64`, default `2`).
- `export.json` reports Live2D PSD compatibility notes under `baked` when blends or colour space need attention.
- **GIMP / Krita verification:** `verify: true` reopens PSD and ORA headlessly and writes `import.json`. Open the **PSD** in GIMP (not ORA) to preserve resting sRGB appearance, because GIMP's ORA importer composites soft edges and Multiply shadows in linear light.
- **Rest corrections:** PSD and ORA bake signed rest corrections into the merged preview; to reproduce them from separate layers, use the Artpipe layer set or parts sidecar.

## Shared bends and rig exports

For a continuous parent chain sharing one flexible material, define `bend_groups` (`driver`, `members`, `pivot`, `zone` along the centreline from fixed to moving; one group per part; exclude carriers wider than 1.6× the driver at the joint; pass `bend_groups: []` to keep rigid cuts). `spine` and `dragonbones` bake 33 poses per driver as vertex deforms (hiding rest corrections during motion) and map clip time to motion in a parameter manifest (`export.json` lists omitted motions). For Live2D, use the PSD together with `live2d.bends.json`.

## Review

Open layers.psd in your rigging tool: one movable part per layer, sensible names, nothing baked across parts.

Run `./art describe layerexport --full` for fields, defaults, outputs and requirements.
