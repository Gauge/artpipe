# relight

Apply new lighting to a picture or layer stack and write separate shading, shadow and highlight layers.

Read when: applying new directional, point or emissive lighting to an image, `layerset.json` or `flatlit.json`, with separate shading, shadow and highlight layers.

## Engines and planning

Choose `engine: "computed"` (default) for cutouts, exact detail and smaller GPUs, or `engine: "redraw"` (`edit_engine: "klein"` or `"qwenedit"`) for whole pictures and dramatic mood shifts. Under `redraw`, `relit.png` is the generated image while `computed.png`, `shading.png`, `shadow.png`, `highlight.png` and `stack/layerset.json` remain the computed pass (pass `stack/layerset.json` to `layerexport` for a PSD). Inspect `relight.json` (`same_detail`, `lost`, `moved_px`, `burnt`) and brightness after `redraw`, and try another seed if details shift.

```sh
./art plan '{"goal":"relight","input":"input/still.png","lights":[{"direction":[-0.6,0.5,0.6],"colour":"#ffd9a0","intensity":0.8}],"ambient":[0.15,0.18,0.3],"seed":17}' --save warm-relight
./art doctor --job warm-relight
```

## Lights, maps and limits

- **Compositing formula:** `relit = albedo × shading × shadow + highlight` in sRGB (`shading` and `shadow` use Multiply; `highlight` uses Add). Shapes and alpha stay unchanged, so different light passes crossfade cleanly.
- **Maps and GPU:** Supply optional `albedo` (or `albedo_source: true` for flat art), `normal` (OpenGL +Y up), `depth` (larger = nearer) or `guide`. Without `depth`, opaque images (`shape: "auto"` or `"depth"`) estimate depth on GPU with Depth Anything V2 Small (Apache-2.0); everything else runs on CPU.
- **Lights and masks:** Each `lights` entry takes `direction` `[x, y, z]` or `position` `[x, y, z]` + `radius`, `colour`, `intensity`, `shadow`, `softness`, `bands` (cel steps) and `layers`. Use `emissive` for glowing areas and `unlit` (mask, layer or `"distance"`) for skies, screens or signs (`unlit.png`).
- **Shadows and backlighting:** Sky, sun, moon, text, paper backdrops and emissive/unlit layers neither cast nor catch shadows unless `no_cast` or `no_catch` overrides (`[]` enables all). Backlighting (`z < 0`) creates a rim on cutouts (set `ambient` for the front), whereas an opaque scene only dims — cut out the subject first. Painted-in source shadows stay unless separated with `layerise` first; relighting can be weak when maps are estimated.

## Review

Compare relit.png with the input: shapes and edges must match, shadows must fall away from the light, and nothing should look tinted instead of lit.

Run `./art describe relight --full` for fields, defaults, outputs and requirements.
