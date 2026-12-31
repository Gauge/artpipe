---
audience: dev
covers: [tools/dev/samples_models.py, eval/artpipe/samples/makers_3d.py, eval/artpipe/samples/models.lock.json]
verified: 33f852f9c
---
# 3D inputs of the sample report
Read when: a recipe needs a model, a figure or a scene. The recipe format: [SAMPLE_RECIPES.md](SAMPLE_RECIPES.md).

## The models

`models.lock.json` lists pinned model assets with source addresses, sizes, hashes, a line of text, a group and tags. The files are fetched when
first needed into `data/artpipe/sample-models`, never into Git. All have one form: metres, upright on the ground, facing +Z, their
own rig, clips and materials untouched below a node `Model`.
Groups: `prop` `animal` `furniture` `person` `building` `tool` `vehicle` `food` `plant` `kit` `robot`.
Tags: `rigged` `animated` `t-pose` `textured` `uv` `real-material` `closed` (no open edges) `solid` (closed, wound one way, at most six parts) `dirty` (torn or doubled geometry) `scan`
`thin` `several-parts` `small` `tree` `toy` `seat` `sofa` `drawers` `low-table` `house-plant` `ornament` `matte` (no gloss, a pattern all over) `surface` `plain-top`.
The seed shuffles the list and deals it out, so the samples of a kind show different models. Models no report has shown come first. A small change of size makes each a new file,
and the page marks each model an earlier report showed.
`"same": "NAME"` takes the model of another input.
When adding a model, record source and terms, and check the normalized result with the fixed camera. The loader only accepts the hosts declared in `samples_models.py`.

## Makers

| `make` | Options | Gives |
|---|---|---|
| `model` | `of`: a group or a list of them, `is`, `not`: tags, `min_triangles`, `max_triangles`, `max_width` (width for height), `clip`, `same` (below) | GLB of a real, free model |
| `figure` | as `model`, `rigged`, `apart`, `height` | GLB of a clothed adult in T-pose. The largest piece of clothing is called Body |
| `pose` | as `model`, `at` 0 to 1 | GLB of an animal at one moment of its `clip`, without a rig |
| `damaged`, `painted` | as `model` | GLB with holes, crumbs and doubled faces. PNG of its colour picture, painted over |
| `foreign`, `scan` | as `model`, `format`: `obj` `stl` `ply`. `count` | The model in another file format, or as a cloud of coloured points |
| `photo` | as `model`, `angle` | PNG of the model on a patterned mat, seen from a fixed distance |
| `corner`, `scenery`, `spray`, `head`, `locks`, `garment` | see `makers_3d.py` | An empty room corner, a layer of a landscape, a leafy twig, a head, hair lines for it, a vest |

Example: `{"make": "model", "of": ["prop", "food"], "is": ["textured"], "not": ["thin"], "max_triangles": 14000}`.
