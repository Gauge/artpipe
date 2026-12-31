# light_split

Split a picture or existing layer stack into albedo, shading, highlights and surface maps.

Read when: splitting a picture or layer set into albedo, shading, highlights and surface maps (`flatlit.json`) for `relight` or [turn3d](../turn3d/README.md).

## Split a picture or layer set

Pass **exactly one** of `input` (single picture) or `layerset` (existing stack keeping layer names, groups and draw order):

```sh
./art plan '{"steps":[{"id":"lit","kind":"light_split","input":"input/scene.png"}]}' --save split-light
./art plan '{"steps":[{"id":"lit","kind":"light_split","layerset":"@RUN:scene/layerset.json"}]}' --save split-layers-light
```

- **`engine: "auto"` (default):** selects `marigold` for a canvas-filling picture and `cpu` for a transparent cut-out or a `layerset`. Installed availability never silently changes this choice.
- **`engine: "marigold"`:** runs Marigold IID Lighting v1.1 and Normals v1.1 on CUDA (about 7,000 MiB GPU memory, 45–140 s; requires `torch`, `transformers`, Diffusers Marigold pipelines and weights). Separates paint (`albedo`), light and cast shadows (`shading`), and reflections/lamps (`highlight`). **Licence condition:** CreativeML Open RAIL++-M restricts listed uses and carries over to downstream outputs. If Marigold is missing, the run stops before work; either install it, cut out the subject first, or set `engine: "cpu"`.
- **`engine: "cpu"`:** runs on the processor with bevel normals and automatic light fit (no model or licence conditions). Leaves a canvas-filling single picture unsplit with a warning.

All maps are estimates; pass `flatlit.json` to `relight` or `turn3d` (`bundle`).

## Review

Check albedo for baked shadows and highlights. Compare the composite against the source and inspect the fitted light facts in flatlit.json.

Run `./art describe light_split --full` for fields, defaults, outputs and requirements.
