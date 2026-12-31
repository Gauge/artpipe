# layeredge

Refine a rough element mask into alpha and a straight-alpha foreground.

Read when: refining a rough mask or element list into straight-alpha foreground PNGs and alpha mattes. Follow the [scene guide](../../../../docs/artpipe/LAYERS.md) for full-scene layering.

To lift an object or garment from an accepted `edit` removal (`input`, `behind`, `mask`), use [layerise](../layerise/README.md) instead of `layeredge`. For opening background gaps inside a single subject, use `cutout`.

## Refine masks or elements

Supply `input` and exactly one of `mask` or `elements` (`elements.json` from [layerfind](../layerfind/README.md) or `parts.json` from `segment`). Use `element` (one name or a list to union) to process specific parts.

```sh
./art plan '{"steps":[{"id":"edge","kind":"layeredge","input":"input/still.png","elements":"@RUN:find/elements.json","element":["arm","hand"],"engine":"feynobg"}]}' --save refine-edge
```

- **Engine choice:** Default `auto` measures `edge_crispness` in `edges.json` and chooses `outline_cpu` for crisp edges or `vitmatte_base` for soft edges (smoke, glow, blur). `auto` never selects `plate_cpu` automatically; set `engine: "plate_cpu"` explicitly only with an exact rendered `plate`. Use `hard` (or `pixel_art: true`, which requires `auto` or `hard`) for binary/pixel-art masks, `given` for exact supplied alpha, and `trimap_cpu` with `plate` (and optional `foreground_rgb`) for bright light on pure black or translucent material. Optional `trimap` uses `0` background, `128` unknown, `255` foreground (rejected by `hard`, `given`, `none`, and `inside_outline`).
- **Opaque paint lifted off a plate:** Set `inside_outline: true` with `plate` and `engine: "auto"` or `"feynobg"` (plus `limb: true` for an arm or leg on same-colour cloth) to run the shared lift along a narrow border. Answer numbered gaps on `places/gaps.png` via `places` with the sheet sign (`{"sheet":"1a2b3c4d","P1":"drop"}`). Use `shoulder` (and optional `elbow`) with `engine: "none"` to preview the outline sheet before drafting a removal.
- **Resting correction and limits:** When a soft edge over `plate` does not reconstruct the picture exactly, lay `foreground/NNN_rest.png` on top at rest and hide it when moving. Open enclosed gaps (such as handles or bent arms) in the rough mask first. Glass, smoke and additive glow remain ambiguous from a single composite.
- **`engine: "pixelmatte"`:** Targets hair, fur, leaves and thin lines. Requires 15 GiB free main memory and about 4,500 MiB GPU memory, often fails on lace, sheer cloth, nets, gaps and hard edges, and must not be used on canvas-filling layers.

## Review

Check hair and fine edges at 100%: no background fringe, no lost strands.

Run `./art describe layeredge --full` for fields, defaults, outputs and requirements.
