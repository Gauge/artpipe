# charlook

Paint named GLB materials, add toon depth parts, pack drawn face parts and bind expression tiles and morph targets.

Read when: editing materials, MToon shading, toon face depth controls, drawn face atlases, expressions or VRM 1.0 export on a self-contained GLB/VRM with unique material names.

## Author materials, atlases and expressions

Supply `input` (static or rigged GLB/VRM; VRM export requires a rigged humanoid) and at least one of `materials`, `atlases`, `expressions`, `vrm` or `preview` (optional zero-based `images` and `proxies` lists).

```sh
./art plan '{"steps":[{"id":"look","kind":"charlook","input":"input/fitted.glb","images":["input/open.png","input/closed.png"],"materials":{"Face":{"shade":"#bd826a","ramp_softness":0.35,"normal_smoothing":0.6}},"atlases":{"Eyes":[{"name":"open","image":0},{"name":"closed","image":1}]},"expressions":{"blink":{"tiles":{"Eyes":"closed"},"morphs":{"Blink":1}}}}]}' --save char-look
```

- **Materials and masks:** `base` and `shade` take `#RRGGBB` or an `images` index (`shade_tint` multiplies base; `replace: true` swaps a material for an opaque surface). Grayscale masks (`specular_mask`, `rim_mask`, `outline_mask`, `face_shadow`) use `images` indices (`rim_mask` sRGB, others linear). Specular uses `KHR_materials_specular` on the PBR fallback because MToon lacks a specular mask.
- **Toon face depth (+Y up, +Z front):** `normal_proxy` (`0..1`, ellipsoid or `proxies[proxy_mesh]`), `nose_shadow`, `cheek_shadow`, `normal_mask`; `threshold_map` (`"bake"`, index, or `"none"`, re-bake after normal edits, needs project shader; shader-free default is `shade_shift` + `ramp_softness`); `hull_width` inverted-hull outline (`hull_creases: false` keeps mouth/nostril/ear creases); `palette` + `palette_box` deriving shade/rim/outline/matcap/ramp from a design image; `hair_shadow` (`casters`, `elevation`, `softness`, `drop`, `strength`).
- **Atlases, expressions and review:** each atlas uses equal-size RGBA tiles on a dedicated material (one tile expression per material at a time). Build morph targets with `rig` (`skeleton: "existing"`) and `charfit` (`transfer_morphs`) first; standard VRM names go to `preset`. Feeding `look.glb` back replaces edited items and appends data — rebuild from source for a compact file. Use `preview` (`target`, `size`, `views` with `yaw`/`expression`/`light`/`threshold`) for Blender review renders.

## Review

Inspect lids, mouth closure, shadow boundaries and outline gaps at several angles. Check named tiles against morph extremes. Orbit the head under several key lights to check proxy normals, hair shadow bands and hull gaps.

Run `./art describe charlook --full` for fields, defaults, outputs and requirements.

## Known issues

- Projected textures stretch under the jaw and along the neck.
- Flat design views without a painted shade tone fall back to neutral darkening; set shade or shade_tint explicitly for flat styles.
