---
audience: caller
covers: [tools/artpipe/refset.py, tools/artpipe/refrig.py, tools/artpipe/refpose.py, tools/artpipe/capabilities/refset/, workflows/artpipe/refset/, eval/artpipe/refset/build.py]
verified: 4f35f1ff
---
# Reference sets for 3D modelling
Read when: building a gated character reference set

Turning a character across views is still unreliable; inspect every view before accepting.

`refset` generates the views a modeller or image-to-3D step needs from one character image: an
orthographic A-pose turnaround, head views, expressions (the 18 VRM 1.0 presets), hands, feet,
range-of-motion poses, items, clothing layers and material swatches.

## Pieces

| File | What it holds |
|---|---|
| `workflows/artpipe/refset/modelsheet.json` | Spec of every image: purpose, camera (yaw, pitch, framing), pose, expression, lighting, background, visibility and consistency group. Pick subsets with `images` (names, `group:NAME`, `tag:NAME`; default `tag:core`). |
| `workflows/artpipe/refset/styles/*.json` | Target looks as data: engine, LoRAs, prompt facts, shading, avoids and VLM look questions (`anime_3d_render`, `anime_realistic`, `anime_cel`). |
| `workflows/artpipe/refset/acceptance.json` | Gate checks, limits and review policy. |
| `tools/artpipe/refrig.py`, `refpose.py` | Posable body and hand skeleton (proportions fitted with DWPose) driving pose control and pose checks. |
| `tools/artpipe/capabilities/refset/` | Capability block: `./art describe refset`. |
| `tools/artpipe/set_registry.py` | Shared character-set registry (`./art set`, `./art describe set`) and `./art sheet REGISTRY --out DIR`. |
| `eval/artpipe/refset/` | Acceptance gate, best-of-N build loop, known-bad proof, pass-rate report, and footwear/turn-angle/pose checks. |

Conventions: yaw turns counter-clockwise, so yaw 90 shows the character's left side facing
image-left. Full-body views share one canvas: figure height 0.86 of the frame, ground line at 0.95,
centred. Each figure is matted onto `background_rgb` with its mask in `masks/`.

## Build a gated set

```sh
python eval/artpipe/refset/build.py --label NAME --input FRONT.png --style anime_3d_render \
    --description "$(cat description.txt)" --inventory inventory.json \
    [--views three_quarter=IMG side=IMG back=IMG] [--corpus identity_refs.json --corpus-outfit TAG] \
    [--turnaround-sheet] [--element-gate --refcheck] [--masks sam3|vlmsam] --candidates 3 --retries 1 --images tag:core
```

- `body_front` is made first and must pass before anything derives from it; `head_front` comes next.
- Each image gets `--candidates` tries with pinned seeds. The gate picks the best pass, retries up
  to `--retries`, and leaves unresolved images out of the set.
- `--element-gate` runs `eval/artpipe/char3d/inventory.py gate` on accepted body views. Default
  `--masks sam3` masks each inventory element by short text phrase (`--masks vlmsam` uses Qwen3-VL
  boxes + SAM 2.1; tune with `--mask-threshold` and `--mask-min-threshold`). Opaque views keep their
  flat neutral backdrop so white clothing retains contrast. Conflicting elements get a masked Klein
  edit referenced to the nearest agreeing view; a whole view regenerates only when most elements
  conflict. Writes `inventory.json` (`artpipe.char3d.inventory/1`).
- `--refcheck` runs `dircheck` ([REFCHECK.md](REFCHECK.md)), adopting colour-only fixes while
  keeping the view's own matte, and routing remaining repair masks through the local fix. Refcheck
  is advisory (`refcheck_advisory` in `build.json`), not a hard gate: it can flag false
  segmentation issues and miss a bad turn angle.
- A kept front (`front_method: "keep"`) is never modified by refcheck, local fixes or redos.
- Local fixes on back-facing views drop `front_only` items and strip their names from the prompt so
  the model does not paint front parts onto the back.
- A final gate re-checks delivered pixels and reverts any refcheck fix that breaks a gate.
  `complete` is true only when every requested image and the element gate pass. Each pass is kept
  under `passes/` and `inventory/pass-N/`.
- `--resume` continues a build in its folder; `--regate` re-checks accepted images.

## Inputs to keep in mind

- Base views use a plain, full, form-fitting bodysuit, a neutral body that garments layer over.
- Proportions follow the reference; defaults apply only when the detector fails.
- Use one source image and one look per set. Mixing styles introduces drift later steps cannot fix.
- Without `description` and `brief`, the `describe` role reads one sentence about age, build,
  skin/surface and hair from `input` (shown under `prompt_additions` during plan when `metered=false`,
  else read at run time and saved in `refset.json`). Passing your own `description` skips that call.
  Without a description, Klein often drifts in skin tone, age or species on turned views; plan and
  run warn when neither a description nor a `describe` role is available.
- The run warns if cheek lightness drifts more than 10/100 lighter or 20/100 darker than `input`. It
  cannot catch wrong age or faces DWPose misses (such as robots).
- For the back view Klein receives the mirrored front so asymmetrical straps or held items stay on
  the right side. Inspect front-only details that can disappear or turn into bare legs on the back.

## More

- [Reference sets: gates and reviews](REFSET-GATES.md): a view fails a gate, or a review waits
- [Reference sets: the front and the turned views](REFSET-VIEWS.md): generating the views themselves
- [Reference sets: poses from the approved front](REFSET-POSES.md): adding poses to an approved front
- [Sharing sets with `./art set`](SETS.md): publishing or reusing a finished set
