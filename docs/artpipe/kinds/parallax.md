---
audience: caller
covers: [tools/artpipe/spatial.py]
verified: 9c95d04e5
---
# parallax: pan through a layered picture
Read when: moving a camera sideways across prepared picture layers

Supply equal-size PNG layers, back to front; the farthest may be opaque. Optional `depths` must match their count, be non-increasing and end at zero. Keep camera rotation fixed, render transparent layers far to near without depth writes, and use `crop` below 1 for movement. Read `pan_limit_xy` in `scene.json`.

## From one picture

```sh
./art plan '{"steps":[{"id":"cards","kind":"diorama","seed":17,"input":"input/scene.png","mode":"layers","count":3,"fill":"cpu","preview":false},{"id":"scene","kind":"parallax","seed":17,"layers":["@cards/layers/00.png","@cards/layers/01.png","@cards/layers/02.png"],"depths":[6,2,0],"crop":0.94}]}' --save pan
./art doctor --job pan
```

Use [diorama](diorama.md) with a supplied depth map to bypass depth estimation. If a depth boundary cuts an object, use named `segment` masks instead. Give `diorama` raster masks from the same canvas in back-to-front order, without `depth`. For movable character joints use registered part masks and [cutoutrig](../../../tools/artpipe/capabilities/cutoutrig/README.md).

Use `./art status RUN --outputs` to find `scene.glb` and the report. At both movement extremes, inspect gaps, halos and copied subjects against light and dark backgrounds.
