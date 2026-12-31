---
audience: caller
covers: [tools/artpipe/cutout.py, tools/artpipe/cutout_*.py, tools/artpipe/named_cut.py, tools/artpipe/capabilities/cutout/, tools/artpipe/capabilities/segment/run.py]
verified: 7752c897f
---
# Plan a cutout
Read when: lifting one visible subject or a group of named things onto a transparent background

Supply a raster image in the project. Run `./art route cutout` for engines and fit, and `./art describe cutout --full` for fields. The primary output is straight-alpha RGBA; `@id/mask.png` is its alpha channel.

## First cut

- **Named subjects:** List parts in `things` to select `engine: named` (SAM 3 plus edge refinement). Disambiguate look-alikes with `box` or `within`. Put touching exclusions in `without`, with `in_front: true` when an exclusion covers the subject (see [named masks](segment.md) for the overlap rule).
- **Single subjects:** Use `engine: flat` for an even backdrop; otherwise the default matte is `feynobg`. See the [cutout contract](../../../tools/artpipe/capabilities/cutout/README.md) for other mattes and edge controls.
- **Hard-to-separate edges:** `engine: backdrop` generates two contrasting drafts to isolate a subject named in `subject` (list props or shadows to exclude in `omit`). Inspect `backdrop-preview.png`, reuse saved drafts with `backdrop_drafts` and pick the primary with `draft_pick`.
- **Limits:** Thin ropes, claws, whiskers and wing tips can drop out, and ground between strands or smoky/matching backdrops can remain. A cutout lifts only visible pixels; use [layer work](../LAYERS.md) to paint hidden areas.

Replace `input/lantern.png` with your file, then plan and check before running:

```sh
./art plan '{"goal":"cutout","input":"input/lantern.png","things":["lantern","hanging chain"],"without":["wooden hook"],"rim_walk":true,"seed":17}' --save named-lantern
./art doctor --job named-lantern
```

## Review and answer

Inspect `pockets-preview.png` for numbered places, `rim-walk.png` and its edge pages when `rim_walk: true`, and `finder/` for named cuts. Check the whole subject against dark and light backgrounds.

Pass the previous cutout to a follow-up `engine: alpha` step, replacing `RUN` with the run ID and referencing place numbers from its review sheet. Each answer affects the whole place, even beyond its enlarged crop:

```sh
./art plan '{"goal":"cutout","input":"@RUN:asset","engine":"alpha","rim_walk":true,"places":[{"P1":"other"}]}' --save lantern-answer
./art doctor --job lantern-answer
```

- `keep` keeps or restores the region; `drop` clears it; `other` swaps in the offered alternative (which can restore foreground or reintroduce background). Re-inspect the sheet after every answer.
- Pass another cutout of the same image as `second_opinion` (plus `opinion_source` if the cutout lacks saved source pixels). Generate a new model opinion in its own step before answering it.
- Clear small openings with `places: [{"drop":true,"points":[[106,87]]}]`, limit by `box`, trace an `area` when the colour also appears on the subject, or trace a narrow wire with `line` and `width`.
- Keep soft edges for hair and fur; set `hard_alpha: true` for binary edges at half opacity. It keeps whole cells on a detected pixel grid, except with `engine: alpha` or correction strokes. Set `clean_haze: false` to keep intentional faint haze on engines that clear it.
- Remove backdrop spill with `despill: "strands"` (hair/fur) or `"rims"` on a follow-up `alpha` step for firm edges. See the cutout contract for restrictions.
