---
audience: caller
covers: [tools/artpipe/workbench/form.py, tools/artpipe/workbench/form_build.py, tools/artpipe/workbench/form_fit.py, tools/artpipe/workbench/form_propose.py, tools/artpipe/workbench/form_shapes.py, tools/artpipe/workbench/form_measure.py, tools/artpipe/workbench/form_views.py]
verified: unverified
---
# Build a 3D model from a form

Read when: building named solids from reference evidence.

Use a form for a first build. For exact copies, use a [hand-written build](WORKBENCH-BUILD.md) and check it against the measured views.

Use a [registered sheet](WORKBENCH-CHECKS.md#registered-reference-sheet). `build3d` can propose, build or fit a form. The native `form_views.py` exports a marked view with pixel and millimetre scales.

- **Propose:** Read `form.questions.jpg`. Confirm a seam before splitting or a mirror before copying. Supply the previous questions when submitting answers. Review weak fits under `several`; confirm which surfaces belong to each part.
- **Build:** Check `shape_status`, `parts_in_pieces` and `look.jpg` where present. `ok` says the command completed. Use the part, view and pixel in `next` to revise the form.
- **Fit:** Start within a few millimetres. Positions and span ends can move independently. Given values stay fixed and some views are withheld. Review `fit_status`, `stop_reason`, `cannot_reach` and `openings`.
- **Compare:** Set `to: "compare"` for baking, registered colour and [ranked differences](DIFFERENCES.md). `texture_used` measures atlas occupancy; `seen_pct` measures colour evidence among mapped texels.

## The form

```json
{"schema": "artpipe.form/1", "name": "assembly", "sheet": "sheet/sheet_views.json",
 "materials": {"oak": {"kind": "wood", "color": "#80603a"}, "steel": {"kind": "metal", "color": "#40547a"}},
 "parts": [
  {"name": "foot", "kind": "plate", "material": "oak", "outline": {"view": "top"}, "span": [0, 10], "round": 1,
   "from": {"span": "front", "round": "assumed"}, "seen": {"top": [[75, 160]]}, "cut": [{"part": "post", "clearance": 0.05}]},
  {"name": "post", "kind": "turned", "material": "steel", "at": [8, 0, 0], "profile": {"view": "front"}, "from": {"at": "top"},
   "seen": {"front": [[189, 180]]}, "joint": {"with": "foot", "how": "fits in", "remove": [0, 0, 30]}}]}
```

Millimetres, Z up, front towards −Y. `sheet` is a path seen from the form. Use the sheet override for a form stored away from its references. The `--kinds` option of `form.py` lists shape fields.

| Kind | For | Main fields |
|---|---|---|
| `turned` | round parts | `profile`, `at`, `axis`, `wall` |
| `plate` | anything cut from an outline | `outline`, `span` or `faces`, `round` |
| `box`, `tube` | blocks, and rods, straps, spouts | `size`; `path`, `radius` or the path's `edges_px` |
| `sections` | long bodies that change | `stations` from several views |
| `carved` | irregular solids | the part's outlines in all views |
| `thread`, `copy` | screw threads, a part once more | `radius`, `pitch`, `depth`, `crest`, `root`, `starts`; `of` |
| `script` | everything else | `file`, `sizes`: your script writes one closed solid to `--out` |

- **Sources.** Every size has one in `from`: a view, `given`, `assumed` or `part:NAME`. An outline, profile or path with a `view` is measured there.
- **`seen`** lists pixels in the middle of the part. Name some wherever `parts.jpg` shows a part in the wrong colour. For parts of one colour use a `span` in the profile or a rough polygon `within_px`: then the outline of the whole object counts.
- **`add`, `keep`, `cut`** hold more shapes of any kind, each with its own `from`. `{"part": NAME}` in `cut` makes the seat of another part, `along` clears its way in. `repeat` and `mirror` multiply any shape. A knurl is a `thread` with many `starts` that keeps (`keep`) the same thread with `left: true`.
- **`round`** of a `box` or `plate` is one radius for all edges, or `[low, high]` for the edges at the two ends of its axis.
- **`joint`** says what holds the part, `how`, and `remove`, its way out. What stands on a part leaves first.
- **`sharp: true`** for a blade, **`flex: false`** for a part whose sizes must stay.

Use a script of your own for a part that no kind follows. Do not simplify the part to make it fit.

## Limits

The form needs the registered sheet. For single photographs use [the one-picture guide](ONE-PICTURE.md). A cross section measured from only one direction uses that width for its hidden width and reports the assumption. Worn or carved surfaces, engraved ornament, serifs and depths that no picture shows stay coarser than the sheet. `fit` uses whole views, so compare small holes and relief in close-ups by eye. Check RAM for the specific geometry before building and baking.
