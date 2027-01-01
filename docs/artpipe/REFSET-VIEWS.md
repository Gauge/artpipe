---
audience: caller
covers: [tools/artpipe/refset.py, tools/artpipe/refset_feet.py, tools/artpipe/refset_turnangle.py, tools/artpipe/refset_poseagree.py, tools/artpipe/refset_rotation.py, eval/artpipe/refset/]
verified: 849f31f9f
---
# Reference sets: the front and the turned views
Read when: generating front or turned views and running standalone view checks.

## Generating front and turned views

- `front_method: "arms_edit"` re-poses only the arms of an approved front (masking skin outside shoulders with 4 px feather; keeps all other pixels exact). `hand_pass` regenerates each hand in a 1024 px close-up because full-figure edits often make fists or stumps. Keep fabric words out of the prompt so bare arms do not gain sleeves.
- `turn_method: "direct_edit"` makes each standing turn as one edit of the accepted front: Klein for 45/90/135/225/270/315° and Qwen-Image-Edit for 180°. With `body_side` present, back-facing views pass it as `canon_side` (Klein) so hanging hair keeps side length. Keep front openings out of back prompts (avoiding a centre-back slit) and generate multiple seeds to choose from. The build's `front_on_back` answer is advice and rejects nothing, so look at each back.
- Cut-out mattes trim faint alpha > 1 px outside the figure (`refset.trim_alpha`) to prevent grey halos.
- To pin the outline of a back view by hand, use the mirrored front for 180°, the 45° view for 135° or its mirror image for 225°. Erode it 7 px, regenerate with Klein, run a clean pass, cut out, and align height/hem.

## Standalone view checks and reviewer

- **Footwear (`eval/artpipe/refset/feet.py`):** checks `heel_gap`, `ankle_de`, `ankle_skin`, and `shoe_dab` (`shoe_de` reported only) against a reference view; run on every view because back views often generate bare feet.
- **Turn angle (`eval/artpipe/refset/turnangle.py`):** checks `torso_sym` (≥ 0.55 at 0/180°, ≤ 0.50 at three-quarters), `--face` DWPose landmarks (≤ 0.6 at 112.5–247.5°, ≥ 0.6 at 270–90°), and `--anchor 180=BACK.png --anchor 90=SIDE.png` for `neighbour_lean` (−0.40 to 0.12). Do not pass a back reference or describe the back in a back three-quarter edit (both collapse turns into straight backs).
- **Pose agreement (`eval/artpipe/refset/poseagree.py`):** checks `outside_change` (ΔE76 > 12), `behind_change` (within 40 px of new limbs), and `islands` (requires `--hair-hue`); requires bare arms on both images.
- **Bidirectional rotation (`eval/artpipe/refset/rotation.py`):** compares opposite-direction rows (`disagree`) and 360° return (`drift`); limits are provisional.
- **Known-bad & reports:** `eval/artpipe/refset/knownbad.py` tests check coverage; `eval/artpipe/refset/report.py` summarizes pass rates.
- **Blind visual reviewer (`eval/artpipe/refset/reviewer.py`):** calls the configured vision endpoint (`tools/artpipe/vlm_client.py`, [endpoint settings](SETUP.md#configure); `roles.judge` for `./art reviews pick` via OpenAI endpoint or [judge adapter](EXTENSIONS.md#provider-adapters)) with 6 shared slots under `data/artpipe/locks/`. Scores side-by-side panel + two crop sheets on `angle`, `dress_front_on_back`, `colour`, `hands`, `hair`, `ornaments`, `seams`, `feet`, returning `score`, `accept`, `defects`. Retries once on empty/truncated JSON (`--max-tokens`, `--timeout`); stalls yield no verdict.

Back to [REFSET.md](REFSET.md).
