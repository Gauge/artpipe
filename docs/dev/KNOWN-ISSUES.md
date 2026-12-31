---
audience: dev
covers: [tools/artpipe/layer_*.py, tools/artpipe/cutout*.py, tools/artpipe/repaint.py, tools/artpipe/visual.py, tools/artpipe/job_queue.py, tools/artpipe/runs.py, tools/artpipe/capabilities/]
verified: 4f35f1ff4
---
# Known issues
Read when: checking whether a poor result is a known limitation of 1.0.

## Draw and edit

- A drawing can miss objects named in the prompt. Generated lettering can be misspelled.
- Adding or replacing an object can ignore part of the request or change nearby areas. Removing mist, foam or glow can leave traces. Large removals can tint the picture.
- Extending a picture can add a frame or shift the tone. Extending flat or pixel art can soften colours or break the pixel grid.
- A second pass can improve detail but does little for photos and leaves out-of-focus backgrounds soft. Regenerating a marked hand or face can miss a feature absent from the source.
- Colour changes apply to the picture or a supplied mask. To change one named object by words, use a local edit.

## Layers

- Cutouts can lose cables, claws, stems and wing tips. They can lift only part of a requested subject. Check doubtful openings and fine edges.
- A round may stop after the first one or two objects for review. Drafts can leave pieces behind, invent parts, or damage objects inside other objects.
- Hidden paint can fail around overlapping people, letters and fine details. Klein is the default for changing pictures. FLUX.3 is a named choice where offered, and commercial use of results is limited to businesses below $5 million in annual revenue. Busy scenes can fail with either model.
- Nets, lace, lattices and transparent surfaces remain hard to separate. Crossed arms can defeat joint splitting. A shoulder may show a seam when turned. Joint splitting is unreliable on robots and animals. Turning lattice parts can bring background along.
- A shift or turn preview can look complete while the newly visible area still needs paint. For staged review see [Taking a picture apart](../artpipe/LAYERS.md).

## Other 2D tools

- Photographed bricks and boards can fail to line up in repeating outputs. Automatic tile transitions were usable in 2 of 4 tests, and procedural material sets in 1 of 4.
- Mask cleanup alone can leave background inside openings. Flat-art depth can get the outline right while missing relief inside it. Relighting can look weak and does not remove existing painted-in light from a sprite.
- Text detection can find text whose removal leaves fragments. SVG tracing is best suited to flat and pixel art. Photos and engravings can lose important detail.
- Pixel art drawn directly can need a cutout. Walk and run cycles, named poses, expression sets and turnarounds can change the subject or introduce broken limbs or facial details.

## Runs

- Waiting for a run can return as soon as the current status needs a caller action. Read that status before using `--wait` again.
- If a direct input file has changed since an unfinished run recorded it, recovery can refuse it. Plan a new run using the changed input.
