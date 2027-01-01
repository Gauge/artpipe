---
audience: caller
covers: [tools/artpipe/workbench/form_fit.py, tools/artpipe/workbench/form_propose.py, tools/artpipe/workbench/form_evidence.py]
verified: unverified
---
# Fit clean parts to a registered sheet

Read when: estimating thin widths, tilt or a rough prior.

Use `build3d` in `fit` mode to refine an existing [form](FORM.md). To propose a form from a registered sheet with `--clean` or `--rough`, use the native `form_propose.py` tool. `--clean` refuses proposals that need hand-built shapes. Check `unresolved` and `replaced` for unsupported or substituted parts. Opposite views can support a through-cut. Standard proposals also offer carved solids.

Tilt uses centrelines from independent full views. Thin widths use subpixel alpha and report repeat spread and estimated uncertainty in `thin_widths`. `measured_axes` lists views and angular agreement. Given values and dimensions tied to source parts stay fixed. Source maps identify the photographed pixels when available.

`--rough` gives the proposal an approximate mesh in the sheet frame. A GLB uses metres, Y up. An STL uses millimetres, Z up. A JSON record accepts `mesh` or `shape`, scalar or three-axis `uncertainty_mm`, and an affine `to_form_mm` after unit conversion. Give an uncertainty for a photostart mesh from its registration and scale. Photo evidence checks candidates and supports cuts.
