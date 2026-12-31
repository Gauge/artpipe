---
audience: caller
covers: [tools/artpipe/block_jobs.py, tools/artpipe/registry.py, tools/artpipe/steer.py, tools/artpipe/layer_steps.py, tools/artpipe/layer_work.py, tools/artpipe/capabilities/layer*/]
verified: 4f35f1ff4
---
# Building blocks
Read when: you want to know how blocks, helpers and layers fit together

## How blocks work

`./art route` lists one main block per job; each does the job and calls its helpers. `./art route NAME --full`
lists `helpers` and a helper's `main_block`, while delivery and check tools show `tool`. Use a helper by name
to rerun, edit or replace one step; nothing is chosen for you.

`./art describe KIND` prints fields, defaults, engines and limits; `./art route KIND` prints an editable brief
and guide. Check the guide for review and bench results. `./art plan` warns when an operation has never
run, and `route` and `describe` include `limitations` where recorded.

Run one block with `./art make KIND '{...}'`, or put it in a job as a step. `./art status MANIFEST --outputs` lists what
a step wrote. Options can add outputs.

For approved results, see the [asset catalog](CATALOG.md).

## Layers
[LAYERS.md](LAYERS.md) helps you decide what to split, how it moves and where it goes. This part lists the blocks.

`layerise` takes one picture apart from front to back and paints what lay behind each thing. Layer masks can be usable even when the hidden paint fails. Check thin contours and nested parts. Nets, lace and see-through structures are difficult to separate. You decide what comes apart (`elements`, `changes`, `tree` from
`layerfind`), look at each layer and under it, and paint again only what failed (`redo`). Shadows leave with their thing on
Multiply layers. Klein is the default for drawing hidden pixels in rounds. `fill: cpu` gives a rough colour estimate. See [layerise](../../tools/artpipe/capabilities/layerise/README.md) for round review and figure profiles. Check `step_licenses` in the plan before shipping.

Each stage is also its own block, to rerun, edit or replace:
`layerfind` (named element masks in `elements.json`), `partsplit` (a figure's movable parts; `tree.json` has
parents and joints), `layeredge` (soft edges), `layerorder` (visible
layers in depth order, `layerset.json`), `layershadow`, `layerfill` (hidden pixels, `engine`),
`layerclean` (specks, edge colours, exact restore), `layerwork` (one piece of work on one layer) and `layerexport` (`formats` png, psd, ora and trimmed
parts, with sibling `tree.json` and `masks/` beside PSD/ORA and rich tree/motion fields in `parts.json`).
`verify: true` reopens the PSD and ORA in GIMP and Krita and writes `import.json`; with neither
installed it reports `no importer available`. GIMP opens ORA soft edges in linear light, so use the PSD in
GIMP. `livesplash` animates a `layerset` directly from `tree.json` (or explicit `motions`) in an offline HTML
page, at the pace the tree or `play` gives each part, and `cutoutrig` accepts a `layerset` directly using its finished joint paint without adding any.

Compare the resting composite with the source, then move each part to expose the hidden paint. `open` in `report.json`
names the places that still look wrong. Unnamed things stay in the background. Hidden pixels are guesses, marked by
`completed` and `made` masks in `layerset.json`.
