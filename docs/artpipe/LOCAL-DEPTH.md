---
audience: caller
covers: [tools/artpipe/item_occlusion.py, tools/artpipe/item_crossings.py, tools/artpipe/item_mend.py, tools/artpipe/item_owners.py, tools/artpipe/item_order.py, tools/artpipe/item_draw.py, tools/artpipe/item_isolate.py, tools/artpipe/item_profile.py, tools/artpipe/item_register.py, tools/artpipe/capabilities/undress/run.py]
verified: 849f31f9f
---
# Local depth in step 2
Read when: one part crosses in front of an object and continues behind it elsewhere.

[Object drawing](SIX-SHAPES.md#generating-a-layer-after-peel) tests other part masks in the dressed view (including kept parts and later layers). Keep outermost-first rows and `under` links; local crossings need no extra removal or shape job.

## Reading crossing records and completion status

Check the object's `occlusion` field in `2-layers/step.json` or its row in `undress.json`. Each angle with a detected crossing points to a relative record such as `occlusion/000/stack.json` listing candidate labels, `contacts` (`xywh` support for `middle` vs `peer`) and fill evidence. Disconnected regions can support different orders for the same pair; a tie stays uncertain.

- **`uncertain`:** keeps evidence and ordinary fallback with no public local stack (`ordinary` / `view_evidence` record ordinary-completion attempts).
- **`complete`:** confirmed split with an opaque colour estimate over the inferred hidden span. `applied: true` (`fit_status: "verified"`) confirms transfer into `object_VIEW.png` while preserving observed partial alpha and openings. If fitting cannot honour support (for example exposed skin overlaps the gap or a replacement take overrides the patch), `applied` is `false` (`fit_status: "uncertain"`, `fit_reason`) and the local stack stays unshrunk for inspection.
- **Colour donors:** fills sample only pixels carrying a registered mark of the object (`donors` counts `measured_pixels` vs `unmarked_pixels`). Unmarked isolated pixels stay observed in `object.png` but never donate colour; name an inset as part of the object to mark it. Insufficient marked pixels keep the fill `uncertain`.
- **`backing`:** tested independently; only a confirmed second crossing and fill yield `complete`, otherwise `backing` keeps observed pixels only.
- **Tone and colour audit:** `generated_support.colour` compares the delivered view against its local cut after shared tone fitting; a difference > 2 levels per channel (outside intentionally repainted `rim_repainted_pixels`, shift in `tone_shift_lab`) triggers mending.

## Ordering evidence and ownership

`orders` records each meeting place (`front`, `by`, `sure` in `sure`, `likely`, `guess`, `unknown`). Evidence priority: `interruption` → `outline` → `depth` (processor depth map; `depth_unavailable` if uninstalled) → `marks` → `wide marks` → `other views` → `faint depth` → `under` (list fallback). Guesses, `unnamed_pieces`, and `shared_pieces` appear in `open` for review. `one_piece_by` (`depth` or `under`) records why interrupted ends form one piece; without either, `assumed_pixels` counts guessed paint.

`layers/seen-pixels.json` tracks unowned or double-owned seen pixels; contact shade and mixed edges live in `rest_VIEW.png` on top (`at_rest` compares both), and `stack_VIEW/` adds hidden paint. For a Klein source, hidden paint reuses the build, LoRAs and step count. Other models can reuse their recipe for supported masked fills. Fallback to Klein is noted in `open`.

## A fault is mended

On a check failure, step 2 mends and rechecks up to three times, keeping the best measured picture: restores visible pixels and recorded hidden fill → clips to outline and fills gaps → fixes colour/edge → regenerates with a new seed (preserving source details such as buckles). Unclosed gaps extend nearby paint, counted in `unproven_pixels`. `faults` names an area that stays open. `covered_check` regenerates only failing hidden patches. `repairs` and `first_faults` record attempts; imperfect layers still deliver with `faults` and `open` (keep, regenerate, or supply `own_VIEW.png`; `undrawn` marks unseen layers).

## Rebuilding the local area

Composite `bottom_to_top` from `stack.json` in straight alpha at sheet resolution on transparent pixels:

1. `behind.png` (backing; `behind-generated.png` marks hidden continuation beneath the object).
2. `object.png` (visible object plus hidden continuation; `generated.png` marks generated pixels in white).
3. `front.png` (entirely observed crossing foreground).

`generated_masks` pairs each cut with its binary mask. Replace only occupied source pixels so partial source alpha is never double-applied. Hide `front.png` to inspect colour, borders and continuity (an inaccurate patch can still composite cleanly). Local depth stays in the dressed camera for review and supplies no independent 3D placement; `object_VIEW.png` follows [drawing and fitting rules](SIX-SHAPES.md#generating-a-layer-after-peel).
