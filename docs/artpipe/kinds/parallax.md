---
audience: caller
covers: [tools/artpipe/spatial.py]
verified: 4f35f1ff4
---
# parallax: a flat scene with depth
Read when: giving a picture depth when the view moves

Fields and defaults: `./art describe parallax`.

Supply equal-size PNG `layers` back to front with transparent margins; if set, `depths` matches their count, never rises and ends at 0. This writes a self-contained `scene.glb` (unlit, perspective camera) and `scene.json` with `pan_limit_xy`. Keep rotation fixed, draw transparent layers far to near with viewer depth writes off, and set `crop` below 1 to pan.

## From one picture

For a scene, save this job with the source at `input/scene.png`. Use `./art doctor --job JOB` first. Depth guides the bands, `diorama` fills their occlusions, and `layers` saves the editable OpenRaster stack and its composite. If the fill leaves a smear, check fit again and use `fill: "inpaint"`.

```json
{"steps":[
  {"id":"z","kind":"depth","seed":17,"input":"input/scene.png"},
  {"id":"cards","kind":"diorama","seed":17,"input":"input/scene.png","depth":"@z","mode":"layers","count":3,"fill":"cpu","preview":false},
  {"id":"stack","kind":"layers","seed":17,"layers":["@cards/layers/00.png","@cards/layers/01.png","@cards/layers/02.png"]},
  {"id":"scene","kind":"parallax","seed":17,"layers":["@cards/layers/00.png","@cards/layers/01.png","@cards/layers/02.png"],"depths":[6,2,0],"crop":0.94}
]}
```

Use `segment` with named `parts` when a depth boundary cuts through an object. Pass its `masks/NAME.png` files to a separate `diorama` step in `masks`, back to front, with the same source and without `depth`. Keep full canvas dimensions and zero offsets.

For a character, use `segment` masks for head, torso, arms, legs and carried object. Pack the stack with `layers`, giving each layer the same `input` and segment `mask`. Use `maskparts` with joint boxes, margins and fill prompts for hidden joints (boxes use CPU; fills need ComfyUI) and pass full-canvas RGBA parts to [cutoutrig](../../../tools/artpipe/capabilities/cutoutrig/README.md).

List output paths with `./art status RUN --outputs` and read `pan_limit_xy` in `scene.json`. Inspect every layer and joint at rest and at movement extremes inside the pan limit on dark and light backgrounds, checking for gaps, halos and copies of the removed subject.
