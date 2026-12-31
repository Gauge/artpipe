# layerfind

Find outlines for named objects with `sam3`, or propose visible parts of a person or compound object with `ming`.

Read when: naming the visible parts you want to separate from a picture. For lifting those parts and generating the paint behind them, use the [layer workflow](../../../../docs/artpipe/LAYERS.md).

## Find named objects

Use short phrases in `elements`. Give each object a unique `name` and distinguish similar objects with `place` or a pixel box `[x0,y0,x1,y1]` in `at`. Set `only: true` to search only for your phrases.

```sh
./art plan '{"steps":[{"id":"find","kind":"layerfind","engine":"sam3","input":"input/still.png","seed":17,"only":true,"elements":[{"name":"pot","say":"blue cooking pot","place":"left"}]}]}' --save find-pot
./art install --dry-run --job find-pot
```

Replace the path and object name with your own. Use the accepted `tree.json` as `tree` on a `layerise` step to lift the selected objects.

## Find or revise parts

For a figure or compound object, select `engine: "ming"` and list elements from front to back. Put the background last with `role: "scene"`. To revise a saved proposal on the processor, pass the original image as `input`, the saved `elements.json` as `within`, and keep `engine: "ming"`. The proposal's `takes.json` and `takes.npz` must be beside `elements.json`. Use `tree.json` for the lift step described earlier.

```sh
./art plan '{"steps":[{"id":"find","kind":"layerfind","engine":"ming","input":"input/person.png","within":"input/proposal/elements.json","pick":{"sleeve":"B"}}]}' --save revise-parts
```

Compare `take-A.png` and `take-B.png`. Choose A or B under the original part name in `pick`. Use `rename` to correct names and `give_to` to place numbered paint.

With `sam3`, pass `within` and `apart` to search for named parts of an accepted outline. If a numbered piece holds two things, use `name_pieces` to separate them, then use a separate call to assign the paint with `give_to`.

## Review

Compare `preview.png` with the source. Each moving object needs its own outline. Check `not_found` in `find.json`, and inspect the crops in `questions/` before choosing which outlines to accept.

Run `./art describe layerfind --full` for fields, defaults, outputs and requirements.
