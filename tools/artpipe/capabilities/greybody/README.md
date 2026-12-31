# greybody

Find the grey body under the clothes of a drawn figure from its four dressed views.

Results vary from one input to the next. Look at each one before you use it.

Read when: estimating the plain grey dummy body beneath a dressed adult figure's four views for step 2 of [six steps](../../../../docs/artpipe/SIX-STEPS.md) (`sheet.png`, `body.npz`, `camera.json`, `body_*`, `trunk_*`, `arm_*`).

## Fit the grey body

Adults only (`age >= 18` in `character.json`). Supply `character` (with `id`, `words`, `age`, `seed`, `trunk`, and `layers`), `sheet` (`1-sheet` folder with `view_*`, `cut_*`, `camera.json`), `work` (under `output/` so interrupted runs resume), and optional `seeds` (`1..4`, default `2`; front gets one extra).

```sh
./art plan '{"steps":[{"id":"gb","kind":"greybody","character":"char/character.json","sheet":"char/1-sheet","work":"output/six/example/_greybody","seeds":2}]}' --save grey-body
```

- With `trunk: "own"`, `tools/artpipe/bodysuit.py` generates four grey-suit outlines (starting its own GPU jobs and deleting raw drawings, keeping only outlines), then fits the shared `basemesh` body on the processor inside the dressed silhouettes (`inside_mm` in `greybody.json`; loose/band/hard layers excluded, `close` layers sit on skin).
- With `trunk: "block"` (short or big-headed figures), nothing is generated: builds a closed block trunk, egg head, and dressed-outline limbs.
- Small faults log under `open`; stops if the front or both sides fail to generate or no body fits.

## Review

Look at sheet.png: the body stands inside the clothes in every view, hands, feet and head lie on those of the picture, and its surface is plain.

Run `./art describe greybody --full` for fields, defaults, outputs and requirements.
