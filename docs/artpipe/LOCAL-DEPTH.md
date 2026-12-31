---
audience: caller
covers: [tools/artpipe/item_occlusion.py, tools/artpipe/item_crossings.py, tools/artpipe/item_mend.py, tools/artpipe/item_owners.py, tools/artpipe/item_order.py, tools/artpipe/item_draw.py, tools/artpipe/item_isolate.py, tools/artpipe/item_profile.py, tools/artpipe/item_register.py, tools/artpipe/capabilities/undress/run.py]
verified: 4f35f1ff
---
# Local depth in step 2
Read when: one part crosses in front of an object and continues behind it elsewhere.

The [object drawing](SIX-SHAPES.md#generating-a-layer-after-peel) tests the other part
masks in the dressed view, including kept parts and layers that come off later.
For example, a cord can cover a strip of trim in one place while the rest of the
cord lies underneath. Keep the usual outermost-first rows and their `under`
links. A local crossing needs no additional removal, manual region or shape job.

## Find the assets

Read the object's `occlusion` field in `2-layers/step.json` or the corresponding
row in `undress.json`. Each angle names a `record` relative to the object's folder,
such as `occlusion/000/stack.json`. Use the files named by that record for this
attempt. It lists the source view, object, candidate labels, their evidence and
any fill evidence. A view without a detected crossing has no entry.

When two drawings cross, step 2 compares both possible middle surfaces in
the dressed marks. The middle has to continue under a foreground and pass
over observed backing in the same connected region. Each candidate's
`contacts` gives the region in sheet pixels as `xywh` and compares support for
`middle` and `peer`. A confirmed continuation through the backing has stronger
support than two visible banks alone. A tie leaves the order uncertain.
Disconnected regions can support different orders for the same pair.

- **Uncertain** keeps the evidence and the ordinary drawing fallback. A gap
  between folds can resemble an interruption. There is no public stack.
  When just one interruption is clear, `ordinary` records any attempt to
  complete the object for its regular drawing. The view's `view_evidence` then
  has `ordinary_applied`, `ordinary_fit_status` and `ordinary_fit_reason` with
  the same meaning as the `applied` fields below.
- **Complete** means a confirmed split and an opaque fill over exactly the
  inferred hidden area. The colour remains an estimate. `applied` marks verified
  transfer of this fill into the delivered `object_VIEW.png` after fitting and
  placement checks (`fit_status: "verified"` for registered cloth). Declared
  generated pixels stay opaque at their registered coordinates, and true partial
  alpha and legitimate openings on the observed cut are preserved. If fitting
  cannot honor the declared support (for example, exposed skin overlaps the
  declared gap, placement is refused, or a replacement or opposite-profile take
  replaces the patched sheet drawing), `applied` is `false`, `fit_status` is
  `uncertain` with `fit_reason`, and the local stack and masks remain unshrunk
  for inspection. A separate whole take or placement-only crop can still have a
  local stack for inspection.

A completion takes its colour only from pixels that carry a registered mark of
the object. Isolation can add visible pixels that no mark names: a silhouette
bridged between two marked parts, or an inset taken from unclaimed sheet that
may be nothing but the board behind the object. They stay in `object.png` as
observed pixels, but they neither lend colour nor widen the shape the fill
measures, so the split and the fill rest on the same evidence and a neighbouring
layer completed from the same marks agrees with this one. `donors` in the record
counts `measured_pixels` and `unmarked_pixels`. To let an inset colour a hidden
span, name it as a part of the object so it carries a mark. Where marks alone are
too few the fill stays `uncertain`; the unmarked sheet is never used instead.

`backing` is separate. Step 2 tests whether the visible object interrupts
one observed backing material. Only an independently confirmed crossing and
complete second fill yield a `complete` backing. An `uncertain` backing keeps
only observed pixels, even when the middle object is complete. Follow the
second split and fill evidence in the record's `backing` field.

A fitted patch must keep its paint as well as its opacity. `colour` under
`generated_support` in the placement audit compares the delivered drawing with its
local cut after the shared tone step between views. More than two byte levels in
any channel, on a generated or observed pixel, is a fault and gets
[mended](#a-fault-is-mended). The rim that step 2
repaints on purpose must match that step instead. `rim_repainted_pixels` counts it
and `tone_shift_lab` is the largest tone step.

## Who is in front

`orders` in the layer's row names every place where it meets another part:
`front` is the part in front, `by` the evidence and `sure` how firm it is. Each
place is settled on its own, so one part can lie over another here and under it there.

| `by`, best first | What it reads |
|---|---|
| `interruption` | one surface goes on behind the other |
| `outline` | whose contour runs straight on where they meet |
| `depth` | a clear step in the depth map of the dressed view |
| `marks` | a narrow strand seen on both sides of the other part |
| `wide marks` | the same across a broad gap, when the list agrees |
| `other views` | what the other views agree on |
| `faint depth` | a small step in the depth map |
| `under` | the list order, only when nothing else answers |

`sure` is `sure`, `likely`, `guess` or `unknown`. Guesses are named in `open`: look
at those places. The depth map comes from the small model that
[layerorder](BLOCKS.md) uses, on the processor, once for each view. When it
is not installed, `depth_unavailable` says so and the other evidence decides.

Where a nearer part lies between two seen ends, the piece runs on under it. That span
is generated, and an open rest of it is a fault.

Two notes ask you to look: paint like this layer that
no name covers (`unnamed_pieces`), and a separate piece that two layers name
(`shared_pieces`).

## A fault is mended

When a check finds a fault, step 2 mends the drawing and asks the same check
again, three times at most. The best measured picture is kept. In order: the
visible pixels come back from the picture and the hidden ones from their recorded
fill, the drawing is cut to the measured outline and an open part filled, its colour
and its edge are set right, and last it is drawn again with another seed. A detail
that a redrawing lost, like a buckle, also comes back from the picture.
A gap that no drawing closes is continued from the paint beside it, and `faults` says so
(`unproven_pixels`).

A whole drawing also shows places the picture does not. `covered_check` compares each
such patch with the material seen beside it. Only a wrong patch is drawn again.

`repairs` in `placement_audit` or `seen_check` lists each try. `first_faults` holds what
was wrong at the start.

An imperfect layer is still delivered. `faults` in its row and a line
in `open` say what is wrong. Keep it, draw it again or put your own `own_VIEW.png` beside it. `undrawn` is left for a layer of which nothing
can be seen.

## One owner for each seen pixel

`layers/seen-pixels.json` counts seen pixels in no layer or in two. What a layer gave up
goes to the neighbour with its paint or to the body. The rest stands in `open`.
Contact shade and mixed edges lie in `rest_VIEW.png`, on top. `at_rest` compares both.
`stack_VIEW/` adds the hidden paint.

`covered` says what a hidden outline rests on and how sure it is. It is always filled.

## One piece or two

`one_piece_by` names what says that both ends of an interrupted part are one piece:
`depth` or the list (`under`). Without either the order is a `guess` and
`assumed_pixels` counts the paint that rests on it.

## Which model paints

Hidden paint uses the model, LoRAs, sampler, cfg and prompt that made the sheet when
known. Otherwise, and for whole redraws, Klein paints and `open` says why.

## Rebuild the local area

Use straight alpha at the sheet resolution and position. Read `bottom_to_top`
relative to `stack.json` and composite in order on transparent pixels.

1. `behind.png` holds the backing. Its alpha is the backing mask.
   `behind-generated.png` marks any continuation underneath the object.
2. `object.png` holds the visible object and its hidden continuation within the selected regions.
   `generated.png` marks that continuation in white. Clear those pixels to
   recover the visible cut.
3. `front.png` holds the crossing foreground. Its alpha is the local depth mask.

The `generated_masks` map pairs each completed cut with its own binary mask.
Observed pixels have nonzero alpha outside that mask. The foreground is
entirely observed. To check the first reveal, composite just the bottom two
cuts. To check the second reveal, inspect the bottom cut alone.

Replace only the occupied pixels of the source with this local composite.
Leave everything outside the cuts alone. This preserves partial source alpha
without applying it twice. Hide the foreground to check the patch's colours,
borders and continuity. Even an incorrect patch can reassemble perfectly.

The stack stays in the dressed camera. The regular `object_VIEW.png` and shape
inputs still follow [drawing and fitting rules](SIX-SHAPES.md#generating-a-layer-after-peel).
Local depth
is a draft for review and supplies no independent 3D placement.
