---
audience: dev
covers: [tools/artpipe/occlusion_fill.py, eval/artpipe/test_occlusion_fill.py]
verified: 4f35f1ff4
---
# Completing a narrow surface behind a crossing
Read when: supplying an occluded part of a registered step 2 object drawing or testing its colour.

Draft CPU helper for the [isolated object](../../artpipe/SIX-SHAPES.md#generating-a-layer-after-peel).
The caller identifies the nearer piece, the visible surface behind it and the
part of that surface expected under the crossing. Keep the original masks and
record any doubt about that ordering. A gap between folds can have exactly the
same appearance as a foreground crossing.

## Contract

`complete_occlusion(rgb, visible, hidden, *, support=None)` in
`tools/artpipe/occlusion_fill.py` takes uint8 RGB shaped H×W×3 and boolean
masks shaped H×W in the same view. `hidden` marks the proposed extent on
this object. A foreground object's whole mask can cover other surfaces too.
Optional `support` limits which visible pixels can supply colour. For example,
exclude a stained area while retaining it in the observed outline.

The returned dictionary holds the following fields.

- `rgba` is straight uint8 RGBA. Visible pixels keep the source RGB exactly.
  They and the generated pixels are opaque. Every other channel value is zero.
- `generated` marks only new coverage inside `hidden`. Visible pixels take
  precedence on an overlap. The function never feeds its guesses back into
  another gap.
- `status` is `none` for an empty request. `complete` means that every target
  pixel has a continuation supported by both ends. This describes the evidence
  available to the estimator. Depth, hidden details and true colours remain
  unknown. `uncertain` flags overlapping inputs, weak, missing or conflicting
  evidence, or a fallback. Keep such a preview separate from accepted artwork.
  It can be partial or empty. Use the caller's usual fallback when appropriate.
- `evidence` records an overlap count and one entry per connected gap with
  `box` (row and column starts, then exclusive stops), `target` and `generated`
  counts, method and any reason for uncertainty. Profiles include the sampling
  axis, number of paired and supported pixels, and `bank_difference`, the mean
  of the largest absolute RGB channel difference per pair. These counts
  describe the initial alignment. Check `status` and the per-gap reason for
  uncertainty about stripe placement. A fallback records its method and
  pixel count. All fields are JSON-safe.

## Measurement

The supplied extent and the visible outline define cross sections. The helper
follows fractional positions across the width, aligning the two sides on the
finer end of a taper. It samples up to three nearby observations on each side
and interpolates their medians at the target position. It tries diagonal
sections when horizontal and vertical ones lack full support. A two-pixel
contact rim is excluded when enough donors remain. A section needs two
samples within 24 channel levels of each side's median and at most 48 levels
between the two medians for full support.

On a shallow slope the edge of a stripe can move across pixel centres even
when the two median colours agree. `conflicting_positions` counts fractional
positions with a spread above 48 in any channel across the visible sections.
The helper keeps consistent sharp profiles. It flags `width_extrapolated`
when a sharp profile would require a width outside the range of fully
observed sections or when no such section is available.

For disputed or smooth profiles a second estimate fits the centre and width
to subpixel precision. It favours donors whose pixel centres land close to
the projected position across the strip. The estimate can refine colour only
on the same paired coverage. Weak pairs keep the initial colour in a
complete result. Refinement cannot clear an existing uncertainty.

`alignment_mae` measures mean absolute RGB disagreement between the two
estimates over the paired target pixels. `shifted_fraction` measures the
fraction differing by more than 32 levels in any channel. A mean above 10,
a fraction above 10%, a different paired mask or extrapolated trim width
makes the proposal uncertain. These numbers measure sensitivity to alignment.
Only a separate known-answer test measures hidden colour error.

Forks or missing samples can prevent correspondence. Where opposing donors
still bracket a gap, the smooth pyramid in `tools/artpipe/layer_fill.py`
gives a preview, preferring locally consistent material. Unanchored targets
stay transparent. Tight turns, subpixel stripes, abrupt lighting changes and
entirely hidden motifs remain ambiguous.

[Run the dedicated tests](../process/TESTING.md#run-tests) with module
`test_occlusion_fill`. Withhold the true RGB and measure it in the isolated
object, along with opacity and preservation of visible pixels. An opaque
foreground can conceal a wrong colour or an empty hole on reassembly.
