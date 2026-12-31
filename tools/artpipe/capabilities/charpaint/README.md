# charpaint

Transfer colours and facial features from four character drawings to a textured GLB or named solids on the CPU.

Read when: transferring colours and facial features from character cutout drawings onto a textured GLB or multi-solid assembly on the processor.

## Paint a figure or assembly

Supply an upright `+Z`-facing (`+Y` up) GLB in `input`, plus `front` and `left` transparent cutouts (and `back`/`right` for decorated backs or depth > 35% of front width). Runs on the processor (close-up head repacking uses Blender); generates no new drawings.

```sh
./art plan '{"steps":[{"id":"paint","kind":"charpaint","input":"input/model.glb","front":"input/front.png","left":"input/left.png","back":"input/back.png","right":"input/right.png","body":"shaded","head":"figure"}]}' --save paint-char
```

- **Body and head modes:** `body` is `shaded` (keeps tonal variation), `flat` (solid swatches), or `keep` (preserves existing painted body). `head` is `figure` (estimates neck), `only` (whole mesh is a head), `off` (body method everywhere; use for helmets or isolated objects), or `keep` (preserves finished head via `body_node` or `head_from` height fraction `0..1`).
- **Multi-solid clothes and hidden surfaces:** give each solid a unique node name and one triangle primitive (up to 3M triangles), paint in place before hiding layers, and pass `piece_colours` (`{"Shirt":"#f8f8f0"}`) for hidden base tones. Optional `reference` (aligned textured GLB) guides hidden patterns. Existing UVs must use separate islands in `[0,1]` (textures up to 2432 px on assemblies, 2048 px on single surfaces).
- **Head fitting and close-ups:** `head_fit` bends listed `solids` (`rigid` translates eyes without deformation; corrections > 12% head height skip; always start from original mesh). For built heads, pass `head_parts` + `piece_colours` once without close-ups to get 1024 px `head-*.png` guides, then rerun with `head_front`/`left`/`back`/`right` and at least three `[drawing_xy, guide_xy]` pairs per view in `landmarks`.

## Review

Check cheeks, hairline, cuffs and narrow straps between angles. A different pose or a raised hand can put marks on the wrong surface. For flat or outlined figures, use a separately finished head solid with head=keep.

Run `./art describe charpaint --full` for fields, defaults, outputs and requirements.
