---
audience: dev
covers: [tools/artpipe/layer_*.py, tools/artpipe/cutout*.py, tools/artpipe/repaint.py, tools/artpipe/visual.py, tools/artpipe/job_queue.py, tools/artpipe/runs.py, tools/artpipe/capabilities/]
verified: 389757eb7
---
# Known issues
Read when: checking whether a poor result is a known current limitation.

## Draw and edit

- Generation can omit objects or misspell lettering. Object edits can ignore parts of the prompt or shift neighbours; removing mist, foam or glow leaves traces, and large removals can tint the image.
- Canvas extensions can add a border, shift tone, or soften colours and break the pixel grid on flat/pixel art.
- Detail passes add little to photos and leave blurred backdrops soft. Masked hand/face redraws can miss features absent from the source. Colour remaps target the whole picture or a mask; use a local edit to target a named object.

## Layers and 2D tools

- Cutouts can drop thin wires, claws, stems or wing tips; inspect openings and fine edges. Layer rounds can pause early, and drafts can leave remnants, invent parts or damage nested objects.
- Hidden paint struggles around overlapping people, text, fine detail and busy scenes. Klein is the default edit model; FLUX.3 is opt-in where offered (commercial use limited to businesses below $5 million annual revenue).
- Nets, lace, lattices, transparent surfaces, crossed arms, robots and animals remain hard to separate or split cleanly; rotated shoulders or lattices can expose seams or pull background. Previews can look complete while uncovered areas still need paint ([Taking a picture apart](../artpipe/LAYERS.md)).
- Repeating photo textures, tile transitions and procedural material sets can misalign. Flat-art depth misses interior relief; relighting does not strip painted-in lighting. Text removal can leave fragments; SVG tracing suits flat and pixel art, not photos or engravings. Direct pixel-style output may need a cutout; motion cycles, poses, expressions and turnarounds can drift or break anatomy.

## Runs

- `--wait` returns whenever status needs caller action; check status before waiting again.
- Recovery can refuse unfinished runs if a direct input file changed; plan a new run instead.
