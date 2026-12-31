---
audience: caller
covers: [tools/artpipe/refbrief*.py]
verified: 4f35f1ff
---
# Reference intake and the character brief (`./art brief`)
Read when: supplied images establish a character

Stage 0 of the character workflow. Nothing is generated here.
The owner supplies images and says what to take from each; an agent proposes regions and values; the owner approves or corrects them on the intake board before any generation starts. <!-- policy -->

## Names

| Name | Meaning |
|---|---|
| Reference image | An image the owner supplies. Never generated. | <!-- policy -->
| Role | What is taken from a reference: one of `art_style`, `render_look`, `body_shape`, `proportions`, `skin_tone`, `face`, `hair`, `outfit` (whole or named `items`), `accessories`, `colours`, `pose`, `expression`, `lighting`, `notes`. Each role can have a region, a priority (1 is highest) and an ignore list. |
| Character brief | The merged record (`brief.json`): plain facts, the reference and region behind each role, measured targets, conflict decisions, a gap list and answer-key files. |
| Intake board | The sheet showing each reference with its regions marked and labelled, plus the extracted targets. The owner approves it before any generation. | <!-- policy -->
| Base image | The first generated front (stage 1). |
| Model sheet | Everything generated later: turnaround, poses, close-ups, expressions. |
| Answer key | A real image (or one view of a sheet) held out and used only to grade generated views. |

## Quick start (one call, no image viewing)

```sh
./art setup                     # once per install: ask your user the questions it returns
./art brief intake DIR sheet.png "outfit from this sheet" art.png "style only" --approve agent
```

`intake` needs no checks first: it reports missing weights, small or hidden parts itself
(`./art doctor --job brief` lists the files it needs, if you want to know beforehand). Its one
SAM 3 batch waits for the shared GPU queue (seconds when idle, minutes behind other jobs), so allow a
long timeout; progress lines go to stderr, and if interrupted `./art brief intake DIR` continues.

Or one `--note` for all images ("outfit from the sheet, style from the other image"). Without
`--approve`, read the summary and run `./art brief approve DIR --reviewer agent`.

`intake` adds the images, splits sheets, picks roles from the notes plus measurements, finds the
outfit items with one SAM 3 sweep, measures colours and proportions, merges, and gives every open
conflict a default decision. It prints compact JSON: what each image and view gives (`*` marks a
default, not a note), item names, palette (hex base colours), conflicts, gaps, `choices` (defaults and
any change instructions, with `DIR` standing for the brief folder), `unnamed` (parts of the figure no
item covers, located without viewing), `cost` (seconds, SAM 3 batches,
vision calls: 0 unless `--ask` or `--describe`) and `next`. After any change, `./art brief intake DIR`
(no images) measures again and prints the same summary. Notes name roles in plain words (style, outfit, hair, skin, face,
pose, body, colours, lighting, expression); `only`, `not X` and `hold out the side view` work.

| Choice | Default |
|---|---|
| Design source (outfit, accessories, colours, hair, face, skin, body, pose) | the image a note gives the outfit, else the sheet |
| Style source (art style, render look; one image only) | the image a note gives the style, else the other image |
| Lighting | the style source |
| Style text | none: generation gets the style image and its crops; `extract --describe` adds words (vision calls) |
| Sheet views | front: everything above; back: outfit back; side and extra views: answer keys |
| Items | SAM 3 sweep over common garment, accessory and jewellery words plus `held object` for props (`--items` names them instead) |
| Unnamed regions | figure parts no item, hair, skin or face covers: listed under `unnamed` with box, share, colour, `where`, `at_hand` and `maybe` names; left out of the items until named |
| Conflicts | the design source's value (flat sheet colours) |
| Gaps | generate options at the stage that needs them; the reviewer picks |
| Board image | not rendered; `./art brief board` is for humans |

## Steps (each part on its own)

```sh
./art brief init BRIEF --name NAME
./art brief add BRIEF art.png --note "style and render look only" --role art_style --role render_look
./art brief add BRIEF sheet.png --note "outfit from the front view; side view held out" --ignore art_style
./art brief prepare BRIEF                      # split sheets, cut out, flag problems
./art brief edit BRIEF sheet '{"answer_key":"side"}'
./art brief role BRIEF '{"ref":"sheet","view":"front","role":"outfit","items":["jacket","boots"]}'
./art brief prepare BRIEF --ask                # again, now that roles exist; --ask uses the vision reviewer
./art brief extract BRIEF --describe           # targets per role (SAM 3, DWPose, Lab)
./art brief merge BRIEF                        # conflicts and gaps
./art brief board BRIEF --out output/.../C0-intake
./art brief decide BRIEF colour:hair --use ROLE_ID --reason "TEXT"   # settle a conflict, then merge again
./art brief edit BRIEF ROLE_ID '{"description":"TEXT","by":"owner"}' # correct a written description
./art brief approve BRIEF --reviewer owner     # --notes "TEXT" keeps review notes; --changes "TEXT" withholds approval; refused while a conflict is open
./art brief status BRIEF                        # one JSON summary of what the brief holds
```

- Every reference needs `--note`. Roles are a bare name or a JSON object with `role`, `view`,
  `region` (`"figure"` or `[x0, y0, x1, y1]` in reference pixels), `items`, `priority`, `ignore`, `note`.
  When SAM 3 misses or over-reaches an item, `item_phrases` (`{"item": ["other phrase"]}`, masks are
  unioned) and `item_regions` (`{"item": [x0, y0, x1, y1]}`: the mask is limited to the box, or is
  the figure inside the box when SAM 3 finds nothing; the item records `"region": "marked box"`) help.
- `art_style` and `render_look` must come from one reference image; a second source is refused.
  A role on an answer-key reference or view is refused.
- `prepare` cuts each figure out by its own pixels (neighbouring views' boxes often overlap), drops
  parts with no body (DWPose mean body confidence under 0.35: logos, callouts, a device drawing), and
  proposes view names and facing (yaw 90 faces image-left, as in [REFSET.md](REFSET.md)).
  Corrected or approved views keep their boxes on later runs. A colour cast is corrected only when no
  colour-reading role (`skin_tone`, `colours`, `hair`, `outfit`, `accessories`, `art_style`,
  `render_look`, `lighting`) uses the image; otherwise it is only flagged.
- `extract` writes crops and masks under `extract/REF/VIEW/ROLE_ID/`; measured values are stored in
  `brief.json` under `targets`. Colours are CIE Lab (D65) clusters with share and hex; conflicts use
  CIEDE2000. Hair masks union the phrases `hair`, `long hair` and the hair role's `items`.
- `merge` decides conflicts by priority and records the reason. Equal priorities and notes that
  contradict the pixels (`./art brief fact BRIEF TEXT --item hair --colour #RRGGBB`) stay `open` for
  the owner. `decide` records the chosen source (`use`: a role ID, or `note` for a fact), who and why;
  merge keeps that decision and sets the palette entry from it. Corrected descriptions survive
  `extract --describe`. Gaps are views no outfit, shape, pose or hair role covers, feet, hands or face no used
  view shows, unused roles except `notes` and warned cut-off or hidden parts. Each gets the brief's `gap_plan`
  (default: generate options at the stage that needs it, the vision reviewer picks, the owner can override).
  The reviewer picks in rank order (`./art reviews pick check.json`, [REFSET](REFSET-GATES.md#fewer-reviews-log-rank-order-trust)):
  gate passes only, best measured first, stop at the first accept. `--ask` and `--describe` requests
  go through the shared review log, so an identical question about the same pixels is not asked twice.
- `status` returns one JSON summary: each reference with its views and note, the roles by role name, the
  role names no role covers, a count of roles per status, whether every reference is prepared, the role
  IDs that have targets, the references' `warn` and `block` flags, and every conflict, gap, the approval record and
  the brief's problems. An empty `problems` list means the brief has nothing that makes it unusable.

## More

- [Character brief: format, checks and limits](REFERENCES-FORMAT.md): reading or editing brief.json
- [Character brief: grading generated views](REFERENCES-GRADING.md): running `./art brief check`
