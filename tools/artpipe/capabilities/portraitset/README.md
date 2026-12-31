# portraitset

Batch expression edits, assembled expression sheets and a removable blink from one approved portrait.

Read when: generating expression variants, a contact sheet (`sheet.png`) and an optional removable blink overlay (`blink.png`, `closed.png`) from one approved close-up portrait.

## Generate expressions and blink

Pass `input` (a close-up where the face is at least one-fifth of image height; smaller faces lose detail and show face borders) and a nonempty `expressions` list of prompt strings or `{"name","prompt","seed"?}` objects (lowercase names up to 32 chars; reserved: `base`, `sheet`, `blink`, `closed`, `set`).

```sh
./art plan '{"steps":[{"id":"expr","kind":"portraitset","input":"input/portrait.png","expressions":[{"name":"smile","prompt":"Give the subject a small smile."},{"name":"surprised","prompt":"Raise both eyebrows."}],"blink":"Close both eyes.","sheet":true,"consistency":true,"seed":42}]}' --save portrait-expr
```

- **Face and eyes masks:** detected automatically via `face-points` (logged in `set.json` under `found`). To override, pass **at most one** of `face` (source-sized grayscale mask) or `face_box` (`[x,y,width,height]`), and with `blink` at most one of `eyes` (widened softly inside the face) or `eyes_box` (used as given; both require `blink`). Recheck custom boxes for each new portrait.
- **Reuse and checks:** pass an earlier `set.json` in `base` to copy unchanged expression PNGs byte-for-byte and render only new/changed entries. Set `consistency: true` to score DINOv3 face similarity and Oklab palette match against `base.png` (required for `min_similarity`). `max_outside_mae` caps raw RGB drift outside the face (`0..255`). Optional `look` (looklock v1, no adapters) pins reference, model, style, palette and seed. Delivered edits must preserve protected pixels and source alpha.

## Review

Check registration, gaze, expression, seams and identity across base.png, expressions and sheet.png. Toggle blink.png over base.png.

Run `./art describe portraitset --full` for fields, defaults, outputs and requirements.

## Known issues

- Expression edits can turn the nose or gaze and reshape facial hair or hairlines.
- Eye makeup or lid colour can fade or shift on blink edits.
