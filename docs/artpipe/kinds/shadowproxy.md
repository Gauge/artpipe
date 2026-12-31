---
audience: caller
covers: [tools/artpipe/shadowproxy.py]
verified: ffb0f4dad
---
# shadowproxy: a flat shadow under a cut-out
Read when: placing a soft flat shadow under a cut-out or building shadow geometry for a 3D engine.

Check the shadow shape and grounding on the intended background. `shadowproxy` runs on the processor and generates `contact_shadow.png` (for [compose](../../../tools/artpipe/capabilities/compose/README.md) or [layers](layers.md)) plus a 3D shadow proxy GLB.

`contact_shadow.png` is square: scale it to roughly foot width by one-fifth of that height and place it beneath the cut-out. `./art run workflows/artpipe/flat-shadow.json` shows this pattern:

```json
{"steps":[
  {"id":"shadow","kind":"shadowproxy","input":"$figure"},
  {"id":"flat","kind":"transform","input":"@shadow/contact_shadow.png","ops":[{"op":"scale","size":[220,44]}]},
  {"id":"scene","kind":"compose","layers":[{"image":"$ground"},{"image":"@flat","x":60,"y":388},{"image":"$figure","x":50,"y":100}]}
]}
```

`workflows/artpipe/shadowproxy.json` demonstrates 3D engine outputs:

```sh
./art make shadowproxy '{"input":"input/sprite.png","depth":"input/depth.png","normal":"input/normal.png","proxy":"hull","decal_mode":"alpha"}'
./art make shadowproxy '{"input":"input/sprite.png","diorama":"input/scene.glb","normals":["input/n0.png","input/n1.png"],"filter":"nearest"}'
```

- **Proxy GLB (`proxy.glb`):** bottom-grounded (`y = 0`) shadow caster in `hull` (watertight outline), `crossed` (`cross_planes` 2–6 quads), or `capsule` (`capsule_segments` 8–64), bounded by `height`, `thickness`, and `max_triangles`, validated with `glbcheck`.
- **Contact decal (`contact_shadow.png`):** soft-falloff RGBA ground decal in `radial` or `alpha` mode (`decal_size`, `decal_softness`, `decal_opacity`, `decal_scale`).
- **Lit `MASK` cards:** emits a grounded lit `MASK` `card.glb` (`lit_card`, `alpha_cutoff`, `roughness`, `filter`) with embedded `normalTexture` when `normal` is given, and upgrades unlit `BLEND` dioramas to `diorama_lit.glb` when `diorama` is given.
