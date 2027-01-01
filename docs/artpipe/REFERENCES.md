---
audience: caller
covers: [tools/artpipe/refbrief*.py]
verified: 849f31f9f
---
# Reference intake and the character brief (`./art brief`)
Read when: supplied images establish a character.

Stage 0 of the character workflow; nothing is generated here.
The owner supplies images and says what to take from each; an agent proposes regions and values; the owner approves or corrects them on the intake board before any generation starts. <!-- policy -->

## Terms

| Name | Meaning |
|---|---|
| Reference image | An image the owner supplies. Never generated. | <!-- policy -->
| Role | Trait taken from a reference: `art_style`, `render_look`, `body_shape`, `proportions`, `skin_tone`, `face`, `hair`, `outfit` (or `items`), `accessories`, `colours`, `pose`, `expression`, `lighting`, `notes` (with optional region, priority where 1 is highest, and ignore list). |
| Character brief | Merged `brief.json` holding roles, measured targets, conflict decisions, gaps and answer-key files. |
| Intake board | The sheet showing each reference with its regions marked and labelled, plus the extracted targets. The owner approves it before any generation. | <!-- policy -->
| Answer key | Held-out real image or view used only to grade generated views (roles on answer keys are refused). |

## Quick start

```sh
./art setup                     # once per install: ask your user the returned questions
./art brief intake DIR sheet.png "outfit from this sheet" art.png "style only"
./art brief board DIR --out intake-board.png
```

The board command writes `intake-board.png` inside `DIR`.

`intake` reports missing weights itself. Its SAM 3 batch queues on the shared GPU, so allow a long timeout. If interrupted, rerun `./art brief intake DIR` to resume. Review `choices`, `unnamed`, `conflicts` and `gaps` and show the board for approval before using the command in `next`. It includes the actual folder and accepts the proposed conflict defaults. An open conflict gives a `choose` form for the topic, source and reason. `brief decide` names the merge command in `next`, and `after_a_change` names the intake command that re-measures after an edit.

Defaults: design traits come from the outfit note (else the sheet); `art_style`/`render_look` come from one image only (a second source is refused); sheet front supplies design, back supplies outfit back, side/extra views become answer keys; conflicts default to the design source; `./art brief board` renders the human intake board.

## Step-by-step commands

```sh
./art brief init BRIEF --name NAME
./art brief add BRIEF art.png --note "style and render look only" --role art_style --role render_look
./art brief add BRIEF sheet.png --note "outfit from front; side held out" --ignore art_style
./art brief prepare BRIEF [--ask]
./art brief edit BRIEF sheet '{"answer_key":"side"}'
./art brief role BRIEF '{"ref":"sheet","view":"front","role":"outfit","items":["jacket","boots"]}'
./art brief extract BRIEF [--describe]
./art brief merge BRIEF
./art brief decide BRIEF colour:hair --use ROLE_ID --reason "TEXT"
./art brief approve BRIEF --reviewer REVIEWER [--notes "TEXT" | --changes "TEXT"]
./art brief status BRIEF
```

- Every reference needs `--note`. Roles are a bare name or a JSON object with `role`, `view`, `region` (`"figure"` or `[x0, y0, x1, y1]` in reference pixels), `items`, `priority`, `ignore`, `note`. Use `item_phrases` (`{"item":["phrase"]}`) and `item_regions` (`{"item":[x0,y0,x1,y1]}`) when SAM 3 misses or over-reaches an item. `art_style` and `render_look` must come from one reference image (a second source is refused); a role on an answer-key reference or view is refused.
- `prepare` cuts out figures, drops non-body callouts (DWPose confidence < 0.35), proposes view labels/yaws (yaw 90 faces image-left, as in [REFSET.md](REFSET.md)), and skips colour-cast correction on any colour-reading role (`skin_tone`, `colours`, `hair`, `outfit`, `accessories`, `art_style`, `render_look`, `lighting`).
- `extract` writes crops/masks under `extract/REF/VIEW/ROLE_ID/` and CIE Lab/CIEDE2000 targets in `brief.json`. Corrected descriptions survive `extract --describe`.
- `merge` settles conflicts by priority; equal priorities or pixel-contradicting facts (`./art brief fact BRIEF TEXT --item hair --colour #RRGGBB`) stay `open` (approval is refused while any conflict is open). Reviewer picks run in rank order (`./art reviews pick check.json`; see [REFCHECK.md](REFCHECK.md#fewer-reviews-log-rank-order-trust)); `--ask` and `--describe` use the shared review log cache. An empty `problems` list in `status` means the brief is valid. Read `conflicts` and `approval` before using it.

See [Character brief format, checks and grading](REFERENCES-FORMAT.md) for `brief.json`, intake flags, `./art brief check` and `refset` brief options.
