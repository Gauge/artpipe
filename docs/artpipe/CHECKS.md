---
audience: caller
covers: [tools/artpipe/checks/, tools/artpipe/inspect*.py, tools/artpipe/fastdiag*.py, tools/artpipe/glbcheck.py, tools/artpipe/wavcheck.py, tools/artpipe/qacheck.py, tools/artpipe/refcheck.py, tools/artpipe/dircheck.py, tools/artpipe/animqa*.py, tools/artpipe/health*.py]
verified: 7752c897f
---
# Checks
Read when: reading a quality check result, choosing a check or setting media health limits

## Step checks

Step checks write JSON reports in output folders and leave input files unchanged; some options run local models and write diagnostic files.

- **[glbcheck](kinds/glbcheck.md):** container integrity, geometry and action readiness. Invalid structure fails the step, and `glbcheck.json` then holds only the error; `warnings` are informational (`ok` stays true).
- **[wavcheck](kinds/wavcheck.md):** levels, clipping, loop continuity and beat alignment. Any entry in `warnings` sets `ok` to false.
- **[qacheck](kinds/qacheck.md):** ranks comparable images, frame sequences, audio or binary glTF (GLB) files against metric limits (`ranking`, no `ok` field); `hard_failures` exclude a take from `ranking`.
- **[animqa](kinds/animqa.md):** timing and registration checks on sprite frames; inspect diagnostic sheets and playback at target speed.
- **[dircheck](kinds/dircheck.md):** shape, palette, timing and pivot agreement across views; any entry in `hard_failures` sets `ok` to false. With an element inventory, it runs [refcheck](#refcheck).

## refcheck

Run `refcheck` through `dircheck` with an element inventory as `input`. Measurements use no artificial intelligence or human judgement; missing masks are generated via default `sam3` unless `masks=inventory` selects existing masks. It checks framing, row alignment, front/back mirror symmetry, silhouette hull reprojection, left/right pair symmetry, 3-colour Lab palette against the medoid view, connected-part counts and surface faults (specks, background spread, halo, banding, blur ratio, paste seams).

Findings report view, element, metric, value, limit and `ok`; failing masked findings include `highlight` in `report.json` and sheet entries in `failing.json`. Limits come from consistent-set spread and are never raised to make a set pass. See [REFCHECK.md](REFCHECK.md) for the full table and limits.

## inspect

`./art inspect IMAGE...` returns measured verdicts and ranks two or more images without returning images: `pass`, `verdict`, `score`, `fails`, plus `pick` and `ranking` for batches (`--short` trims output). Use `--checks` (`fast`, `all` or named checks; automatic when omitted), `--ref`, `--brief` and `--crop`:

```sh
./art inspect turn_01.png turn_02.png --checks seams,palette --ref approved.png --brief brief/ --crop head --short
```

`--diag` runs offline processor checks to rule out broken images without judging quality or passing/failing them. Run without `--style` by default (a declared style uses narrower ranges). Opt-in groups (`text`, `hands`, `body`, `prompt`, `quality`, `safety`) run only when named and produce no range findings; `--diag text` reads text when PaddleOCR (`PP-OCRv4`) weights are staged. `findings` lists exact facts (`kind: "fact"`) then out-of-range metrics (`kind: "outside_range"`) with the names of `associated` settings. Each metric holds its `range_of`, `clean_outside` and the setting values (from `--settings` or embedded PNG metadata); multi-image calls add `batch` near-duplicate metrics. Run `./art describe inspect` for all checks, fields, cost and reliability:

```sh
./art inspect render.png --diag
./art inspect edited.png --diag --init source.png --settings '{"denoise": 0.45}'
```

## Media health

Every step records `result.health` (batch members: `batch[].health`) with `media`, `metrics` and `elapsed_ms` (measured after structural decoding); `./art status RUN --full` includes `unavailable` reasons. Health records stay in the run and do not alter outputs.

Run `./art describe KIND --full` for per-media metric names (`image`, `animation`, `audio`, `video`, `mesh`, `text`, `other`). Optional scans (`integrated_lufs`, `true_peak_dbtp`, video frame scans, animation clip and palette scans) run only when named in `health.measure` or `health.limits`.

Measurement caveats: `uv_coverage` checks `TEXCOORD_0` attribute availability and cannot assess UV packing (unchecked mesh topology stays `null`); `flicker` (mean absolute luma second difference / 510) is raised by fast motion and cuts; `language` uses transcript evidence or a function-word and script heuristic, which can be ambiguous or misidentified on short, mixed or unsupported text; `integrated_lufs` and `true_peak_dbtp` can be `null` on silence or clips under 400 ms; single animation frames have no seam or jitter.

Only `health.limits` gate a step: set inclusive `min`/`max`, or `eq` alone (required for `language` and `texture_sizes`), for example `"health":{"limits":{"open_edges":{"max":0},"triangles":{"min":1}}}`. A limit also requests its metric; missing or inapplicable values fail the active limit. Structural, renderer and plugin checks still apply.
