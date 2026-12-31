# dresslook

Ask the vision model that is set up where a dressed 3D figure differs from its drawings, and name the piece to look at.

Results vary from one input to the next. Look at each one before you use it.

Read when: asking the configured vision model where a dressed 3D character from step 6 of [six steps](../../../../docs/artpipe/SIX-STEPS.md) differs from its drawings (`look.txt`, `step.json`).

## Review dressed renders against drawings

Pass `character` (`character.json` with `1-sheet`, `2-layers`, `4-model`, `5-rig`) and `objects` (step 6 output containing `turn_A.png` and pose renders).

```sh
./art plan '{"steps":[{"id":"eye","kind":"dresslook","character":"char/character.json","objects":"@RUN:dress/objects","poses":true,"minutes":10}]}' --save dress-look
```

For an already-finished folder, run `python tools/artpipe/six_eye.py FOLDER`. In a step 6 recipe, deliver `step.json` so `./art character` and `page.html` display `look_here`.

- Compares drawings against 3D renders region by region (head, torso, legs, long skirts) across angles, then checks each pose render when `poses: true` (default).
- Advisory only: never passes or refuses a character, and proceeds with a `why` note in `look_here` if no vision model is configured.
- Respects `ARTPIPE_VLM_MAX_SLOTS` and stops after `minutes` (`1..120`, default `10`) counted from the first free slot, prioritizing front/side regions first.

## Review

Look at every place it names, in the pictures themselves. It names some things that are right and may miss some that are wrong.

Run `./art describe dresslook --full` for fields, defaults, outputs and requirements.
