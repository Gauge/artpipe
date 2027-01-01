# scene3d

Place several GLB models in one scene, in a row or at given places.

Supply self-contained binary glTF models (`.glb`) in `models`. `place[].model` is their zero-based index. Use metres with +Y up. With `at: [x,z]`, place the model on the ground or set `on` to the unique name of an earlier object. Use `at: [x,y,z]` for explicit height. Choose `scale` or `height` for size.

Textures, skins and clips remain. Clips are prefixed by object name. Check `scene.json` for bounds and overlapping boxes. A box overlap is a clue to inspect, especially on uneven ground.

## Review

Render from above and from two sides. Check contact, scale and overlaps.

Run `./art describe scene3d --full` for fields, defaults, outputs and requirements.
