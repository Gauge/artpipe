---
audience: caller
covers: [tools/artpipe/peel.py, tools/artpipe/peel_match.py, tools/artpipe/peel_body.py, tools/artpipe/peel_base.py, tools/artpipe/peel_views.py]
verified: 849f31f9f
---
# peel: undress a figure down to the bald base
Read when: peeling garments one by one from a dressed adult figure's four straight views.

Grown figures only. The label step uses SAM 3 and image generation uses Klein (`PEEL_THROUGH` wraps GPU jobs when a queue command is required).

## Commands

```sh
python tools/artpipe/peel_body.py BODY.npz CAMERA.json OUT_DIR [CUT_000.png]
python tools/artpipe/peel.py FIGURE.json --marks
python tools/artpipe/peel.py FIGURE.json [--until LAYER] [--ask]
python tools/artpipe/peel.py FIGURE.json --take jacket 180 1901
python tools/artpipe/peel.py FIGURE.json --again jacket 180 "The coat reaches the knee."
python tools/artpipe/peel.py FIGURE.json --spot jacket 000 440,340,530,460 "Plain smooth light blue shirt cloth."
python tools/artpipe/peel.py FIGURE.json --whole jacket
python tools/artpipe/peel.py FIGURE.json --sheet
```

## Input manifest (`FIGURE.json`)

```json
{"figure":"guide","who":"a grown man, a mountain guide",
 "views":{"000":"front.png","090":"left.png","180":"back.png","270":"right.png"},
 "body":{"000":"body_000.png","090":"body_090.png","180":"body_180.png","270":"body_270.png"},
 "layers":[
  {"id":"jacket","say":"the green jacket with its collar","parts":{"jacket":"green jacket"},
   "under":"Under it a light blue shirt is seen whole.","under_180":"The back of the shirt is one plain piece."},
  {"id":"shirt","say":"the blue shirt","parts":{"shirt":"light blue shirt"},"bare":true,"rises":"trousers",
   "under":"Chest, back and arms are plain grey dummy.","beside":"The trousers reach up to the waist."}]}
```

- `views`: equal-size registered images (`090` = figure's own left side). `work` defaults to `<figure>_peel`.
- `body`: transparent renders of the accepted dummy (adjacent `trunk_VIEW.png` and `arm_VIEW.png` load automatically; pass `CUT_000.png` to `peel_body.py` to clip tail/wings).
- Top-level `grown` lists parts that stay in the base, e.g. `[{"id":"tail","parts":{"tail":"grey tail"},"area":{"180":"mask.png"}}]`. Set `keep` for unchanged parts (default hair, face and hand) and `over` for parts in front of clothes.
- `layers` (outermost first): `say` (what comes off), `parts` (short finder words), `under` (plus `under_180`/`090`/`270`; naming any item—even after "no"—can make it appear), `bare` (reveals the dummy) and `beside` (what else to generate; empty `""` skips generating unless a covered part underneath needs repair), `rises` (garment continuing underneath up to the waist), `falls` (garment continuing inside boots down to the ankles), `kind` (`cloth`, `hard`, `hair`—hair/beard generate on the head at 1024 px and stop at neck skin height), `colour` (`#rrggbb` start colour for covered cloth), `flat` (lies flat on other clothes so the figure outline stays), `short` (bare noun for the picture model, e.g. `"the jacket, its collar"`; colour and material make it generate the garment again), `without` (`{"000":"before.png"}` views from before [putting on a garment](kinds/edit.md#a-garment-put-on-in-four-views), skipping generation), `goes_too` (what else leaves with it, e.g. `["the strap"]`; its shadow always leaves—naming it makes the model generate one), `from_front` (views e.g. `["180"]` where hidden underlying cloth uses the finished front on every draft), `area` (`{"000":"mask.png"}` per-view masks for places no word finds; `only_area: true` uses only masks with no words), `half` (`"left"` or `"right"`, figure's own side, peeling only one of a pair), `shows` (kept part revealed underneath, e.g. `["hand"]` under gloves), `stand` (alternate leg wording in one view), `natural` (horns/shell/tail, peeled after clothes and before anything it covers, staying in front until then).
- For `--whole`: `alone` (unworn description per view or `all`), `take_whole` (`{"090":"SEED"}` for a join or `"SEED-whole"` for fitted draft), `not_it` (stray marks, e.g. `{"collar":"white collar"}`), `inside` (inner surface per view or `all`, writing `inside_VIEW.png` behind neck, open front or wide sleeve; omitted notes each opening), `take_inside` (chosen draft from `inside_drafts_VIEW.png`), `open_work` (see-through parts, e.g. `["fringe"]`), `colour_from` (first accepted view e.g. `"000"` leading cloth colours on generated views while keeping light and shade).

### Wardrobe behavior fields (`character.json`)

Used by `wardrobe` and later steps (marks take precedence over model wording):
- `openings`: list from `neck`, `arm_left`, `arm_right`, `waist`, `hem`, `wrist`, `thigh`, `knee`, `ankle`, `front`, `side_left`, `side_right`, `back` (empty if laid on).
- `binding`: `soft` or `stiff`. `lies`: `on`, `hangs`, or `round`. `over`: directly underlying layer IDs or `body`.
- `seen_whole` (`{"all":...,"180":...}`), `take` (`{"090":"close"}`), and `courses` (for bands: `{"ends":[{"piece":"coat","held":"sewn"},{"piece":"itself","held":"buckled"}]}` where `held` is `sewn`, `buckled`, `tied` or empty; `{"piece":"free","held":"hangs"}` for a free end).

## Review, `--whole` and `3-base`

Inspect `2-layers/ID/drafts_VIEW.png` (unpicked defaults are marked `not looked at`; `2-layers/_work/peel.json` logs seeds and faults). Use `--take` or `--again` to override; after four refusals peel extends nearby paint or records the piece in `open`. `--whole` requires `seen_VIEW.png`, ranks four drafts when an arm crosses the garment, cuts via `layer_matte.cut_marked`, and writes `whole_VIEW.png`, `inside_VIEW.png`, `alone_VIEW.png` and `worn_VIEW.png` (3D still uses `item_draw.py`).

`peel_base.py` writes `3-base/` (`base_`, `cut_`, `head_`), smoothing shoe-hidden feet and matching median neck skin colour; it refuses a front or back showing a grey dummy hand beside a drawn hand or more than two hands.
