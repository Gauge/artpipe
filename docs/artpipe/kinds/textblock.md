---
audience: caller
covers: [tools/artpipe/capabilities/textblock/, tools/artpipe/textblock*.py]
verified: 4f35f1ff4
---
# Plan text recognition
Read when: reading or removing text in an image

Set `input` and use `mode: find` to get recognized text, boxes and letter masks.
`./art route textblock` shows which scripts the engines support and fit.

- The default `ppocr_v5` reads Latin with accents, Chinese, Japanese, Korean, Cyrillic and Arabic on the CPU, also
  two scripts on one sign. It leaves Greek, Hebrew, Thai and Indic letters unread and warns. Words made only of
  capitals that look Latin (МОСКВА, ΝΟΤΑ) come back as Latin. Name `script` when you know it: a reader that cannot
  read it is then refused.
- `ppocr` reads only Latin without accents and Chinese. Other scripts can come back as Latin look-alikes.
- Use `ppocr_v5` for turned or drawn Latin lettering. Check the number of words against the picture.
- `florence2` can help on stylised Latin lettering. Other scripts can return wrong letters without a warning.
- `qwen3_vl` reads only the regions the text finder marks. Inspect the marks before relying on it. Use doctor to check device fit.

Check for leftover letters and visible fill. For an invented signature or scribble, use `mode: remove` with `mark_boxes: [[left, top, right, bottom]]` in
pixels. It masks only the pen strokes in each box. `find` can miss such marks. Look at the lower edge yourself.

`mode: remove` adds a clean image and transparent text layer. Flat grounds are filled exactly. Elsewhere `fill: lama`,
the default, continues lines and shapes. On grass, gravel and fur the plain
`fill: cpu` was closer, and it is several times quicker;
wide text over textured backgrounds can leave artifacts. Zero detected text is a valid result.

[Full textblock contract](../../../tools/artpipe/capabilities/textblock/README.md)
covers fill settings, output fields and bench results.
