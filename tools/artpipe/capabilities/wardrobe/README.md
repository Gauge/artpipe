# wardrobe

List what a drawn figure wears, outermost first, so that it can be undressed layer by layer.

Results vary from one input to the next. Look at each one before you use it.

Read when: building an outermost-first clothing and object inventory (`character.json`, `wardrobe.json`) from four dressed views for [greybody](../greybody/README.md) and [undress](../undress/README.md).

## Inventory worn layers

Pass `character` (`character.json` with `id`, `words`, `age`, `seed`; existing `layers` are never overwritten), `sheet` (`1-sheet` folder with `view_000..270.png`), and `work` (under `output/`).

```sh
./art plan '{"steps":[{"id":"ward","kind":"wardrobe","character":"char/character.json","sheet":"char/1-sheet","work":"output/six/example/_wardrobe","passes":3,"tries":3}]}' --save wardrobe-list
```

- Queries the configured vision model across `passes` (`1..5`, default `3`) and verifies every item across all four views with SAM 3 (via short sub-jobs; holds no card itself). Majority votes settle ownership, order and hem splits (shorter piece over longer piece).
- **Special items:** anatomical growths (horns, shell, tail, wings, animal ears, mane) move to `grown` unless `words` describe them as worn; hair ornaments peel before hair; collars, cuffs and apron bows stay on their garment; pouches peel with their belt; small jewellery logs in `open`.
- **Behavior fields:** assigns `role`, `kind`, `form`, `take_off`, and fixed descriptors (`openings`, `binding`, `lies`, `over`, and `courses` for bands; defined in [PEEL.md](../../../../docs/artpipe/PEEL.md)). Missing majorities log in `open`; edit `character.json` directly to override.
- **Caching:** reuses a completed list for the same sheet and words unless `again: true` or `./art character FOLDER --again 2-layers`. Without a vision model, stops and asks for manual `layers`.

## Review

Compare the list with the picture: nothing missing, nothing invented, what lies on top comes first.

Run `./art describe wardrobe --full` for fields, defaults, outputs and requirements.
