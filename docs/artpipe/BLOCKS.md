---
audience: caller
covers: [tools/artpipe/block_jobs.py, tools/artpipe/registry.py, tools/artpipe/steer.py, tools/artpipe/layer_steps.py, tools/artpipe/layer_work.py, tools/artpipe/capabilities/layer*/]
verified: 7752c897f
---
# Building blocks
Read when: choosing one capability or splitting a task into separate steps

`./art route GOAL --full` identifies the main block, helper blocks and guide. `./art describe KIND --full` gives fields, outputs, requirements and any recorded limits. Use `./art make KIND JSON` for a single block or put multiple blocks in a [step list](CHAINING.md). Check resulting paths with `./art status MANIFEST --outputs`. Use the [asset catalog](CATALOG.md) for reviewed results.

## Layers

Use the [layer workflow](LAYERS.md) for decisions about what to split, which parts move and where to look. `layerise` works from front to back. Check thin outlines and nested parts. Nets, lace and see-through structures are difficult. Hidden colour is an estimate. Review each round and redo only what fails. Check model terms in the plan.

For separate stages, `layerfind` writes named masks, `partsplit` writes movable parts and joints, `layerorder` writes a layer set, and `layerwork` revises one layer. Use `./art describe layerise --full` for the full recipe and `./art describe layerexport --full` for formats, sibling masks and motion fields.

Set `verify: true` on `layerexport` to attempt reopening Photoshop and OpenRaster exports in installed importers. See `import.json` for the verdict. Use Photoshop format in GIMP when soft OpenRaster edges differ. Inspect the resting composite against the source, then move the parts to reveal hidden paint. Read `open` in the layer report and look at the `completed` and `made` masks in the layer set.

Use `livesplash` to animate a layer set from its tree or explicit motions in a browser. `cutoutrig` can use a finished layer set directly. See `./art describe livesplash --full` and `./art describe cutoutrig --full`.
