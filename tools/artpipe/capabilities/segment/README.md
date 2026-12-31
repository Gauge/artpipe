# segment

Find named parts or geometrically prompted regions and return one soft or hard mask per part with layer order and confidence.

Read when: building per-part masks for named objects, caller vocabularies or geometric prompts. Start with the [named mask guide](../../../../docs/artpipe/kinds/segment.md).

## Inputs and planning

Supply `input` (an image, or an equal-size PNG frame directory for `track: true`), optional `depth` (`depth.png` for `over_under`), and `parts`, `vocabulary`, or both (no fixed vocabulary is built in). Each `parts` entry maps an output ID to `prompt`, `phrases`, `things` (with optional `without` and `in_front: true`), `within`, `box` (`[x0, y0, x1, y1]`), `points`, `negative_points`, `stratum` (`front`, `back`, `none`) or `layer`.

```sh
./art plan '{"goal":"segment","input":"input/lamp.png","parts":{"shade":{"prompt":"lampshade"},"base":{"prompt":"lamp base"}}}' --save lamp-parts
./art doctor --job lamp-parts
```

Run `./art doctor --job JOB` before execution. Outputs are `parts.json`, `inputs.json`, `masks/<name>.png`, coloured `preview.png` and numeric back-to-front `labels.png` (plus `instances/` when `instances: true`, and `tracks.json` when `track: true`).

## Engines and modes

- **Text + geometric:** `sam3` (default, SAM License), `grounded_sam2`, `florence2_sam2`, `vlmsam` (Apache-2.0 / MIT). Text-only: `florence2` (MIT), `clipseg` (Apache-2.0).
- **Geometric only:** `sam2` (Apache-2.0) with `sam2_variant: "small"` takes boxes or points (`./art install --component sam2.1-hiera-small`) when no text weights are installed, or pass an existing source-sized mask downstream.
- Unsupported engine/prompt combinations fail at plan time with alternatives. Workers load verified `.safetensors` in isolated `python -I` processes on the GPU broker at priority 1.
- Choose `mask_mode` (`hard` default, or `soft` with optional `feather`) and `overlap` (`over_under` default, `disjoint`, or `allow`).

## Review

Inspect `preview.png` and per-part mask boundaries, occlusion layer order, small/thin part coverage and missing or merged parts at full resolution.

Run `./art describe segment --full` for fields, defaults, outputs and requirements.
