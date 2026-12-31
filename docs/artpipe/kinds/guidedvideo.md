---
audience: caller
covers: [tools/artpipe/capabilities/guidedvideo/]
verified: 4f35f1ff4
---
# Plan guided video
Read when: animating key pictures or a guide track

`./art route guidedvideo` compares ways and fit. A brief requires `prompt` and at least one of `first`, `last`, `reference` or `track`. Use `first` and `last` for opening and closing images.
`engine: a14b` is tested for camera moves and accepts both keys, or a single `first`, `reference` or `last`.
It accepts neither tracks, `denoise` nor `strength`. Keep the default weight type for the scaled FP8 experts
and use at least two sampling iterations. The `steps` field is an integer in a goal brief.
The job form instead has a top-level `steps` array, with sampling `steps` inside the video item.

`size: small` targets 8 GB. Custom width and height use multiples of 32; below 832 × 480 output breaks into blocks and brightness can drift. Frame count is 4n+1.
Key pictures are center-cropped to fit and restored at the ends. TI2V is the default. VACE
accepts reference or control conditioning. A14B masks apply after decoding. For TI2V masked
repair use `videofill` with `mask_input`.

[Full guided-video contract](../../../tools/artpipe/capabilities/guidedvideo/README.md)
covers tracks, mask polarity, conditioning, grain and loops.
