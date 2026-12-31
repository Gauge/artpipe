---
audience: caller
covers: [tools/artpipe/cutout.py, tools/artpipe/cutout_*.py, tools/artpipe/named_cut.py, tools/artpipe/capabilities/cutout/, tools/artpipe/capabilities/segment/run.py]
verified: 33f852f9c
---
# Plan a cutout
Read when: lifting one visible subject or a group of named things onto a transparent background

Supply a raster image in the project. Use `./art route cutout` for ways and machine fit and `./art describe cutout --full` for fields. The primary output is straight-alpha RGBA. `@id/mask.png` gives its alpha channel.

## First cut

- For a subject made of several visible things, list them separately in `things`. This selects `engine: named`, which finds each item and refines the combined edge. Mark a look-alike with a `box` or `within`. Put touching things that should stay out in `without`, and set `in_front: true` on an exclusion if it genuinely covers the subject. See [named masks](segment.md) for the overlap rule.
- For a single subject on an even background, try `engine: flat`. Without a named selection, the standard matte is `feynobg`. The [cutout contract](../../../tools/artpipe/capabilities/cutout/README.md#options) lists alternative mattes and fine-edge controls.
- `engine: backdrop` uses contrasting drafts to isolate a prominent subject whose edges are hard to distinguish. Name the subject in `subject` and describe any nearby props or shadows to exclude in `omit`. Inspect both candidates in `backdrop-preview.png`. Reuse the saved draft images with `backdrop_drafts` and choose the primary with `draft_pick`.
- Check that the whole requested subject is present. Thin ropes, claws, whiskers and wing tips can disappear, and the cut can retain ground between strands. Smoke and similarly coloured backgrounds are difficult. The cut lifts only visible pixels. Use [layer work](../LAYERS.md) when hidden parts need to be painted.

Replace `input/lantern.png` with your file. Plan and check it before running.

```sh
./art plan '{"goal":"cutout","input":"input/lantern.png","things":["lantern","hanging chain"],"without":["wooden hook"],"rim_walk":true,"seed":17}' --save named-lantern
./art doctor --job named-lantern
```

## Review and answer

Inspect `pockets-preview.png` when the cut produces numbered places. With `rim_walk: true`, also open `rim-walk.png` and follow its edge pages. Check the whole subject against dark and light backgrounds. With a named cut, the finder evidence lives under `finder/`.

Use the previous cutout as the input of a follow-up `engine: alpha` step. Replace `RUN` with its run ID and use a number from its review sheet. An answer applies to the whole place, including any part outside the enlarged crop.

```sh
./art plan '{"goal":"cutout","input":"@RUN:asset","engine":"alpha","rim_walk":true,"places":[{"P1":"other"}]}' --save lantern-answer
./art doctor --job lantern-answer
```

- `keep` leaves or restores the selected region. `drop` clears it. `other` takes the offered alternative, which can restore foreground or bring background back. Inspect the new sheet after every answer.
- To compare a separate cutout of the same picture, pass its path as `second_opinion`. Use `opinion_source` for the original if the cutout lacks saved source pixels. Generate a new model opinion in a separate step before answering its questions.
- Use `places: [{"drop":true,"points":[[106,87]]}]` for backdrop colour inside a small opening. Use a `box` to restrict the search or trace an `area` when the colour also belongs to the subject. For a narrow wire, trace a `line` and set its `width`. The contract gives the exact forms and limits.
- Keep the edges soft for hair and fur. Use `hard_alpha: true` for a binary edge. On a detected pixel grid it keeps whole cells. Check detached haze before removal. On engines that clean it, `clean_haze: false` preserves intentional faint pixels.
- Colour from the backdrop may still show at a soft edge. Use `despill: "strands"` for soft hair or fur, or try `"rims"` on a follow-up alpha step where the background shines through a firm edge. The contract explains when to limit or skip it.
