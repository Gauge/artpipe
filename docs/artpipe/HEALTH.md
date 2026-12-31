---
audience: caller
covers: [tools/artpipe/health*.py]
verified: 4f35f1ff4
---
# Media health
Read when: measuring outputs or setting numeric limits

Each step carries `result.health` and batch members carry `batch[].health` with `media`, `metrics` and `elapsed_ms`. The timer covers the probe after structural decoding. `./art run` and `./art status` show a short summary. `./art status RUN --full` returns the manifest, including reasons for null values under `unavailable`. Non-media primaries use `other`.
Use `./art describe KIND --full` for the metric names. Add `"health":{"measure":["integrated_lufs","true_peak_dbtp"]}` to an audio step for extra measurements. Clip scans, palette counts, FFmpeg level analysis and video frame decoding are optional. Existing reports supply measurements they already computed.
Only `limits` gate health. For example, `"health":{"limits":{"open_edges":{"max":0},"triangles":{"min":1}}}` activates both checks. Use inclusive numeric `min` and/or `max`, or `eq` alone for exact numeric values, language codes or lists of texture sizes. A limit also requests the metric. Missing or inapplicable values fail an active limit. Structural file requirements, renderer contracts and explicitly configured plugin checks still apply.

| Media | Meaning |
| --- | --- |
| Image | Pixel width and height, nonzero alpha fraction, mean normalized RGB jump at partial alpha edges, occupied border fraction, visible fraction hitting an RGB endpoint, equal neighbouring pixel fraction and maximum channel deviation in premultiplied RGBA. |
| Animation | Frame count, maximum pivot distance from median in pixels, fraction of trimmed atlas frames. Optional maximum centroid departure from linear motion in pixels, first/last premultiplied difference over visible union and distinct visible RGB count. Per-clip maxima for tagged sheets. Single frames have no seam or jitter. QA reports retain their own anchor definitions. |
| Audio | Linear PCM peak, full-scale sample count, fraction of exactly silent frames across all channels, maximum absolute channel mean, maximum absolute boundary jump and seconds. Loop reports use the inspected boundary. Optional dBTP and integrated LUFS may be undefined on silence or short clips. |
| Video | Duration in seconds and average fps. Optional exact black and consecutive identical RGB frame counts plus mean absolute luma second difference divided by 510. Motion and cuts can raise this flicker proxy. |
| Mesh | Effective triangles, welded open and nonmanifold edges and components, longest world bounds side, fraction of mesh triangles declaring TEXCOORD_0, material count, primitive instances as estimated draw calls, texture sizes and maximum side. UV coverage measures attribute availability. It cannot assess packing. Unchecked topology stays null. |
| Text | Character count of content and language code. Detection uses transcript evidence or a small function-word and script heuristic. Short, mixed or unsupported text can be ambiguous or misidentified. |

Health records stay in the run and do not alter generated assets.
