# undress

Take the clothes and objects off a drawn figure in four views, layer by layer, down to a plain grey dummy.

Results vary from one input to the next. Look at each one before you use it.

Read when: peeling layers off an adult figure in four views down to the bald grey dummy for step 2 of [six steps](../../../../docs/artpipe/SIX-STEPS.md) (`sheet.png`, `layers/`, `masks/`, `base/`, `undress.json`).

## Peel layers in four views

Pass `character` (`character.json` with `words`, `age`, `seed` and outermost-first `layers`), `sheet` (`1-sheet` folder with `view_*` and `camera.json`), `body` (`body_000..270.png` folder or `body.npz` from [greybody](../greybody/README.md)), and `work` (under `output/` so finished layers resume).

```sh
./art plan '{"steps":[{"id":"undress","kind":"undress","character":"char/character.json","sheet":"char/1-sheet","body":"@RUN:gb","work":"output/six/example/_undress","tries":1,"objects":true}]}' --save undress-char
```

- Runs `tools/artpipe/peel.py` ([PEEL.md](../../../../docs/artpipe/PEEL.md)), spawning its own GPU jobs (holds no card itself). Every layer needs `take_off` (`say`, `parts`, `under`, plus `bare`/`beside`/`flat`/`rises`/`falls`/`shows` as needed) unless it carries `with`.
- `objects: true` (default) also generates each item alone for [SIX-SHAPES.md](../../../../docs/artpipe/SIX-SHAPES.md); items that fail to generate alone log `undrawn` without stopping other layers.
- Mid-grey clothes trigger a darker dummy; close matches flag in `open`. Unpicked defaults stand with an `open` note. To pick or reword a draft, run `peel.py --take` or `--again` on `work/figure.json` and rerun with the same `work`.

## Review

Look at every layer in sheet.png: nothing left of it, nothing else gone, the same person, no bare skin. Then at every thing alone: whole, the same from all sides. undress.json names the weak spots.

Run `./art describe undress --full` for fields, defaults, outputs and requirements.
