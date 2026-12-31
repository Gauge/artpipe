# refsheet

Generate eight registered views of a clothed adult with transparent cut-outs, camera and review measurements.

Check identity, pose and accessories in every view before you use it.

Read when: generating eight registered full-body views of a clothed adult with transparent cut-outs, camera metadata and review measurements for step 1 of [six steps](../../../../docs/artpipe/SIX-STEPS.md).

## Generate an eight-view sheet

Supply `character` (an adult `character.json` with `words`, `style`, `age` 18 or older, `height_m` and `seed`) and `work` (a private working folder under `output/` for resumable jobs; paths outside `output/` or containing `..` are refused). Optional `given` points to a folder with a finished `front.png` or reference images of the same person.

```sh
./art plan '{"steps":[{"id":"sheet","kind":"refsheet","character":"char/character.json","work":"output/six/example/_sheet","tries":4,"edit_engine":"klein","cutout_engine":"feynobg"}]}' --save char-sheet
```

- **Generation and cut-outs:** the front view establishes the outfit; each subsequent angle runs as its own edit job (`edit_engine`: `klein` default or `qwenedit`, up to `tries` `1..4`) and cut-out (`cutout_engine`: `feynobg` default). Keep `work` under `output/` so interrupted runs resume.
- **Lighting and front handling:** `shading_mode` sets front lighting checks (`realistic` checks all shadows; `stylized` checks eyes in shadow). If hard light hits the face on an Artpipe-generated front, a fresh even-light front is generated while `front_first.png` keeps the original; a user-supplied front stays as given (or offers an even-lit candidate in `front_proposal.png`).
- **Vision observations:** when a local vision profile is available, it tracks small front details (place, colour, stratum) across views, repairs a single missing item with a masked edit, and leaves missing observations open in `step.json` alongside measurements and seeds.

## Review

Check the turn, arm and foot position, visibility of each garment and one-sided details against the front. Inspect the cut-outs enlarged at the crown, along sleeves and back and at the soles.

Run `./art describe refsheet --full` for fields, defaults, outputs and requirements.
