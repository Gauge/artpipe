# dress_stack

Fit a layered outfit to a rig and inspect the dressed poses.

Results vary from one input to the next. Look at each one before you use it.

Read when: running step 6 of [six steps](../../../../docs/artpipe/SIX-STEPS.md) to fit a full layered outfit to a rigged character and generate pose checks (`report.json`, `objects/`).

## Fit a staged outfit

Supply `character` (a staged `character.json` whose folder holds `1-sheet`, `2-layers`, `4-model`, `5-rig` and raw shapes) and `work` (a persistent cache folder under `output/`). Optionally pass `labels` (registered `ANGLE/ID.png` masks) or `drawings` (replacement `2-layers` directory).

```sh
./art plan '{"steps":[{"id":"dress","kind":"dress_stack","character":"char/character.json","work":"output/six/example/_dress"}]}' --save dress-stack
```

- Runs on the processor (up to ~14 GiB RAM and 5 GiB disk for large stacks).
- The staged character folder is read-only; finished support fits cache under `work` so reruns reuse completed layers.
- Any layer that fails to fit is recorded in `step.json` while remaining layers continue.

## Review

Compare the turn and the checked poses against the sheet. Inspect open layers before accepting.

Run `./art describe dress_stack --full` for fields, defaults, outputs and requirements.
