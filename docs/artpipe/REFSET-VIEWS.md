---
audience: caller
covers: [tools/artpipe/refset.py, tools/artpipe/refset_feet.py, tools/artpipe/refset_turnangle.py, tools/artpipe/refset_poseagree.py, tools/artpipe/refset_rotation.py, eval/artpipe/refset/]
verified: 4f35f1ff
---
# Reference sets: the front and the turned views
Read when: generating the views themselves

## Making the front and the turned views

- `front_method: "arms_edit"` re-poses only the arms of an approved front, keeping every pixel
  outside the arms (avoiding skirt or outfit drift). Current arms are masked by skin colour outside
  the shoulders (4 px feather), and `hand_pass` redraws each hand in a 1024 px close-up because
  full-figure edits make fists or stumps. Style fabric words stay out of the prompt so bare arms do
  not gain sleeves.
- `turn_method: "direct_edit"` makes each turned standing view as one edit of the accepted front:
  Klein for 45/90/135/225/270/315° and Qwen-Image-Edit for 180°. When `body_side` is in the set,
  back-facing views run after it and pass the accepted side as `canon_side` (Klein) so hanging hair
  keeps the side view's length. Keep front openings out of back prompts (naming them primes a
  centre-back slit), and generate several seeds so `front_on_back` can filter clean backs.
- Cut-out mattes trim faint alpha more than 1 px outside the solid figure (`refset.trim_alpha`) to
  prevent a 2–3 px grey halo when composited.
- Outline-pinned back views mirror the front (for 180°) or the accepted 45° view (for 135°/225°),
  erode by 7 px, redraw with Klein from nearest accepted views, run an unmasked clean pass, cut out
  and align height/hem to the target silhouette.

## Standalone view checks and tools

- **Footwear (`eval/artpipe/refset/feet.py`):** compares footwear against a reference view on final
  pixels: `heel_gap` (trapped background under soles on front three-quarters and sides), `ankle_de`
  and `ankle_skin` (leg colour and bare-ankle share above shoes), and `shoe_dab` (shoe chroma;
  `shoe_de` is reported only because backlighting shifts lightness). Run on every view because back
  views often draw bare feet.
- **Turn angle (`eval/artpipe/refset/turnangle.py`):** verifies the actual angle, not just the
  outline:
  - `torso_sym` (mirror IoU of upper-body skin, rows 0.16–0.38): ≥ 0.55 at yaw 0/180, ≤ 0.50 at
    three-quarters (sides unjudged).
  - `--face` (DWPose face landmarks): ≤ 0.6 at yaw 112.5–247.5°, ≥ 0.6 from 270° round to 90°.
  - `--anchor 180=BACK.png --anchor 90=SIDE.png` adds `neighbour_lean` (normalised DINOv3 similarity
    to back minus profile; limits −0.40 to 0.12), catching back three-quarters that collapse into
    straight backs. Do not pass a back reference or describe the back in a back three-quarter edit:
    both collapse turns into straight backs. Does not judge turn direction (`facing` does).
- **Pose agreement (`eval/artpipe/refset/poseagree.py`):** compares a re-posed front to its source:
  `outside_change` (pixels outside moved limbs with ΔE76 > 12), `behind_change` (non-skin pixels
  within 40 px of new limbs) and `islands` (detached hair pieces, measured only when `hair_hue` or
  `--hair-hue` is supplied). Requires bare arms on both images.
- **Bidirectional rotation (`eval/artpipe/refset/rotation.py`):** compares opposite-direction
  rotation rows at shared angles (`disagree`: silhouette XOR, per-element ΔE76, presence, repair
  mask) and 360° return against the front (`drift`). Limits are provisional starting values.
- **Known-bad & reports:** `eval/artpipe/refset/knownbad.py` corrupts an accepted set to verify each
  check catches its defect; `eval/artpipe/refset/report.py` summarizes pass rates per group.
- **Blind visual reviewer (`eval/artpipe/refset/reviewer.py`):** calls the configured vision
  endpoint (`tools/artpipe/vlm_client.py`, [endpoint settings](SETUP.md#configure)) using shared
  request slots (`data/artpipe/locks/`, 6 by default). For `./art reviews pick`, configure
  `roles.judge` (OpenAI endpoint or [judge adapter](EXTENSIONS.md#provider-adapters)). Defaults:
  `panel_mode="three"`, `checklist_mode="full"`, server-default reasoning effort, one review per
  candidate. Builds a side-by-side panel (up to 1024 px) plus two zoomed crop sheets, scores the
  defect checklist (`angle`, `dress_front_on_back`, `colour`, `hands`, `hair`, `ornaments`, `seams`,
  `feet`), and returns `score`, `accept`, `defects`, elapsed time and token usage. Use `--max-tokens`
  and `--timeout` to override limits; an empty or truncated JSON reply retries once with a new seed,
  and a stall produces no verdict.

Back to [REFSET.md](REFSET.md).
