---
audience: dev
covers: [tools/artpipe/occlusion_split.py, eval/artpipe/test_occlusion_split.py]
verified: 4f35f1ff4
---
# Local depth at an interrupted piece
Read when: checking visible ownership before isolating a layer in [step 2](../../artpipe/SIX-STEPS.md).

Draft CPU component. Call `occlusion_split.split_occlusion(rgb, object_mask, crossing_mask, support=None)`.
Pass an H×W×3 uint8 RGB array and two same-grid boolean masks. Supply the
object to complete first and the potentially nearer piece second. Both
marks may have interruptions or claim the same pixels. Optional keyword
`support` is a boolean valid-pixel mask. Leave it out to use the full image.
The inputs stay unchanged.

## Reading the result

- `confirmed` means at least one locally supported crossing. Subtract `front`
  from the object's visible mark, including where the two labels had
  overlapped. Place `front` above the object and `behind` below it. The
  disjoint masks cover the accepted crossing branch and residual visible
  crossing evidence, respectively. Unresolved label conflicts can leave
  pixels unassigned.
- `hidden` estimates the interrupted footprint under `front` only. It
  gives no hidden colour or texture. Keep this estimate separate from
  observed object pixels for fill and review.
- `uncertain` means weak or contradictory evidence. `none` means no
  supported interruption was detected. Both return empty `front` and
  `hidden`. Keep the original marks and existing [peel](../../artpipe/PEEL.md)
  fallback for both statuses.
- `evidence` records a reason, overlap count and candidate diagnostics.
  Boxes are `[x, y, width, height]` in input pixels. Small unresolved
  ownership regions include exact runs as `[row, start, exclusive_end]`.
  Preserve these for inspection even if a different crossing was confirmed.
  A diagnostic region alone gives no permission to fill.

## What decides

The detector samples singly labelled interiors and distinct outlines. It
allows blends of observed outline colours on marked edges. An unmarked
hole needs two separate object edges before colour can suggest a crossing.
This keeps an empty seam alongside a piece from joining it to a neighbour.

Paired edges define an oblique frame. Both pieces need independent
continuations beyond the intersection, compatible local colours and
a crossing-coloured centre. Both sides of each object end must continue.
The detector abstains if the crossing abruptly narrows inside the gap
relative to the observed widths on both sides.
For a diagonal cord, banks touching at corners alone can remain separate.
The span check excludes raster rounding outside the two banks. Where the
object mark covers nearly the entire gap, it bounds the estimated rim.
At a fork, the detector interpolates the sides of the narrower run past
a local widening to limit how much backing moves to the foreground.

Short tips, near-parallel edges, indistinguishable colours, crowded contacts,
severe curvature and broad attachments can defeat the tests. A painted stripe
or opening with the same local evidence as a crossing can be indistinguishable
in one view. Review uncertain locations and retain the source. The focused
tests exercise both orders, connected backing, overlapping and missing marks,
rotated antialiased edges, conflicting evidence and the fallback masks.
