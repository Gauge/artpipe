---
audience: caller
covers: [tools/artpipe/shadowproxy.py]
verified: 4f35f1ff4
---
# shadowproxy: a flat shadow under a cut-out
Read when: a cut-out or sprite should stand on the ground of a picture

Check the shadow shape and grounding on the intended background.

From a transparent PNG it makes `contact_shadow.png`, a soft flat shadow to lay under the cut-out with [compose](../../../tools/artpipe/capabilities/compose/README.md) or [layers](layers.md); a shadow GLB for 3D engines comes with it. It runs on the CPU.

The shadow is square. Scale it to about the width of the feet and a fifth of that in height, and put it below the cut-out in the stack. `./art run workflows/artpipe/flat-shadow.json` does this for a small lantern:

```json
{"steps":[
  {"id":"shadow","kind":"shadowproxy","input":"$figure"},
  {"id":"flat","kind":"transform","input":"@shadow/contact_shadow.png","ops":[{"op":"scale","size":[220,44]}]},
  {"id":"scene","kind":"compose","layers":[{"image":"$ground"},{"image":"@flat","x":60,"y":388},{"image":"$figure","x":50,"y":100}]}
]}
```

`workflows/artpipe/shadowproxy.json` shows the files for 3D engines.

```sh
./art make shadowproxy '{"input":"input/sprite.png","depth":"input/depth.png","normal":"input/normal.png","proxy":"hull","decal_mode":"alpha"}'
./art make shadowproxy '{"input":"input/sprite.png","diorama":"input/scene.glb","normals":["input/n0.png","input/n1.png"],"filter":"nearest"}'
```

- **Proxy GLB (`proxy.glb`):** bottom-grounded (`y = 0`) shadow caster in `hull` (watertight, its edge follows the outline of the sprite), `crossed` (N alpha-mask vertical quads via `cross_planes`), or `capsule` (`capsule_segments`) mode, bounded by `height`, `thickness`, and `max_triangles`, and validated with `glbcheck`.
- **Contact decal (`contact_shadow.png`):** soft-falloff RGBA ground decal under the place where the sprite stands, in `radial` or `alpha`-projected footprint mode (`decal_size`, `decal_softness`, `decal_opacity`, `decal_scale`) with falloff near the image border.
- **Lit `MASK` cards:** emits a grounded lit `MASK`-mode `card.glb` (`lit_card`, `alpha_cutoff`, `roughness`, `filter`) with embedded `normalTexture` when `normal` is supplied, and upgrades unlit `BLEND` diorama GLBs to `diorama_lit.glb` when `diorama` is supplied.
