---
audience: caller
covers: [tools/artpipe/peel.py, tools/artpipe/peel_match.py, tools/artpipe/peel_body.py, tools/artpipe/peel_base.py, tools/artpipe/peel_views.py]
verified: 4f35f1ff
---
# peel: undress a figure down to the bald base
Read when: garments are to be built one by one from a dressed figure's straight views

```
python tools/artpipe/peel_body.py BODY.npz CAMERA.json OUT_DIR [CUT_000.png]  # render body_, trunk_ and side arm_ files
python tools/artpipe/peel.py FIGURE.json --marks  # mask the dressed views
python tools/artpipe/peel.py FIGURE.json [--until LAYER] [--ask]  # peel all views
python tools/artpipe/peel.py FIGURE.json --take jacket 180 1901  # choose an existing draft
python tools/artpipe/peel.py FIGURE.json --again jacket 180 "The coat reaches the knee."   # save words for the next run
python tools/artpipe/peel.py FIGURE.json --spot jacket 000 440,340,530,460 "Plain smooth light blue shirt cloth."  # carry a patch forward
python tools/artpipe/peel.py FIGURE.json --whole jacket  # extract the whole garment
python tools/artpipe/peel.py FIGURE.json --sheet  # refresh the sheet
```

```json
{"figure":"guide","who":"a grown man, a mountain guide",
 "views":{"000":"front.png","090":"left.png","180":"back.png","270":"right.png"},
 "body":{"000":"body_000.png","090":"body_090.png","180":"body_180.png","270":"body_270.png"},
 "layers":[
  {"id":"jacket","say":"the green jacket with its collar","parts":{"jacket":"green jacket"},
   "under":"Under it a light blue shirt is seen whole.","under_180":"The back of the shirt is one plain piece."},
  {"id":"belt","say":"the brown belt","parts":{"belt":"leather belt"},"flat":true,"under":"The waistband is seen whole."},
  {"id":"shirt","say":"the blue shirt","parts":{"shirt":"light blue shirt"},"bare":true,"rises":"trousers",
   "under":"Chest, back and arms are plain grey dummy.","beside":"The trousers reach up to the waist."},
  {"id":"trousers","say":"the trousers","parts":{"trousers":"brown trousers"},"bare":true,
   "under":"Hips and legs are plain grey dummy.","beside":""}]}
```

- `views`: pictures of one size, the figure at the same place and height. `090` is the figure's own left side.
- `work`: output directory relative to FIGURE.json, default `<figure>_peel`.
- `body`: transparent renders of the accepted body, in place. Use the closed block for short or big-headed figures. For inputs named `body_VIEW.png`, peel picks up adjacent `trunk_VIEW.png` and `arm_VIEW.png` to keep the dummy's far fingers off the hip. Pass `CUT_000.png` to include only the visible parts of a tail or wings in the front body render.
- `layers`: outermost first. `say` is what comes off, `parts` are short words that find it.
- `under`: describe the visible layer underneath. Override with `under_180`, `under_090` or `under_270`. Naming anything, including after "no", can make it appear.
- `bare`: bring out the body. `beside` names what else to generate. An empty value skips drawing unless a covered part underneath needs repair.
- `rises`: a garment that goes on under this one up to the waist. `falls`: one that goes on inside the boots down to the ankles.
- `kind`: `cloth`, `hard` or `hair`. Hair and beard are generated on the head alone, enlarged to 1024 pixels. Skin ends at one height in all views, where the grey body's neck has become twice as wide. Below it nothing of the drawing is used: hair that hung there gives way to the dummy, only a jaw under a beard may reach lower.
- `colour`: `#rrggbb`. A thing that was covered so far starts in it.
- `flat`: lies flat on other clothes, so the outline of the figure stays.
- `short`: the bare noun for the picture model ("the jacket, its collar"). Colour and material make it generate it again.
- `without`: `{"000": "before.png"}`, the pictures from before this garment was [put on](kinds/edit.md#a-garment-put-on-in-four-views). Nothing is generated then.
- `alone` describes the unworn piece by view or for `all`. `whole_drafts_VIEW.png` shows the seen piece, joins and fitted drafts. `take_whole` defaults to the best join. Use `{"090":"SEED"}` for a join or `{"090":"SEED-whole"}` for the fitted draft. `not_it` names stray marks such as `{"collar":"white collar"}`.
- `inside`: what shows in it when unworn, for `all` or one view, for `--whole`: "the inner back of the collar, navy, in shade". It becomes `inside_VIEW.png`, a layer behind the garment, only in its neck, open front or wide sleeve. Without it `--whole` notes each opening. `take_inside`: the draft taken from `inside_drafts_VIEW.png`.
- `open_work`: its own parts that one can look through, as `["fringe"]`. Between their strands `--whole` opens what is not theirs.
- `colour_from`: the first accepted view, as `"000"`. `--whole` leads the cloth colours of the others to it. Light and shade stay. For generated views only.
- `goes_too`: what else leaves with it, as `["the strap"]`. Its shadow always does; naming it makes the model draw one.
- `from_front`: views with hidden underlying cloth, e.g. `["180"]`. Every draft there uses the finished front.
- `area`: `{"000": "mask.png"}`, places of the thing that no word finds, for each view. With `only_area` no words are used.
- `half`: `left` or `right`, as the figure has them. Of a pair only this one comes off.
- `shows`: a kept part that comes out, for example `["hand"]` under gloves. `stand`: other words for the legs in one view.
- `natural` in a layer: horns, a shell or a tail, off after the clothes, but before a piece it covers. Until then it stays in front of everything, like the face.
- `grown`: what is never taken off, as `{"id":"tail","parts":{"tail":"grey tail"},"area":{"180":"mask.png"}}`. They stay on like the face and stand in the base as generated.
- `keep`: parts that never change, by default hair, face and hand. `over`: parts that lie in front of the clothes.

Rows of character.json also say what a thing is like. `wardrobe` asks, a hand may correct:

- `openings`: a list out of `neck`, `arm_left`, `arm_right`, `waist`, `hem`, `wrist`, `thigh`, `knee`, `ankle` (where the body comes out) and `front`, `side_left`, `side_right`, `back` (where it opens). Empty for what is only laid on.
- `seen_whole`: what the picture hides, for `all` views or one: `{"all":"it ends at the knee","180":"the back is closed, without buttons"}`.
- `take`: the draft chosen on `_work/drafts_VIEW.png`: `{"090":"close"}`.
- `binding`: `soft` or `stiff`. `lies`: `on` (on the body or another thing), `hangs` (free below its upper edge), `round` (closed round a limb or the trunk).
- `over`: a list of the ids directly under it, and `body` where nothing of the list is.
- `courses`, for bands: one entry for every run between two holds, `{"ends":[{"piece":"coat","held":"sewn"},{"piece":"itself","held":"buckled"}]}`. `held` is `sewn`, `buckled`, `tied` or empty. `itself` is another run or end of it, `{"piece":"free","held":"hangs"}` an end held nowhere.

Marks count more than the model's words.

The front goes first. Back and sides can use the finished front as their only view reference on alternating drafts. `from_front` uses it for every draft. A bare back usually skips it. A body reference is separate. The prompt asks to preserve the input pose and angle.
Drawings align to the input and use the colour of visible cloth. The accepted dummy supplies the body.

Inspect the full-size drafts and measurements in `2-layers/ID/drafts_VIEW.png`. Use `--take` to choose one or `--again` to save new words, then rerun. The default choice is marked `not looked at`. `--seeds` sets drafts and `--tries` sets rounds.
Peel checks skin where a garment or the dummy should be. After four refusals it extends the nearby surface or leaves the piece on and records it in `open`.
A second pass patches leftovers where it reduces the old layer colours. Otherwise the piece stays `open`. Hair and beard skip this pass.
`--whole` needs `seen_VIEW.png` from a completed peel stage. For an arm across the garment it ranks four single-view drafts by coverage and fit, two garment-only and two arm-free. The output reports the choice and draft notes. Review `whole_VIEW.png`, `inside_VIEW.png`, `alone_VIEW.png` and `worn_VIEW.png`. The 3D stage still uses `item_draw.py`.

`--whole` cuts with the shared cutout (`layer_matte.cut_marked`): a clean contour or the learned matte. Fringe, trim and small holes that the mark holds stay. An outline is below 55 in every RGB channel. When lines do not meet, the shared join takes more of the drawing than the arm hid. Where light lies on light the mark decides.
`draft_join` finds the seam. A half covered far hand is generated whole again with that layer.
Things half covered underneath are drawn whole even with empty `beside`. A bare forearm goes with its sleeve.
`--ask` lets the vision model look for leftovers too.
`refused` records mismatched contours across views or coloured cloth beside the dummy. A configured vision model flags grey cloth or torn strips per stage and view in `open`.

`peel_base.py` makes the finished base in `3-base` plain by one rule. Feet that shoes hid become closed smooth forms. The throat is one line from jaw to chest. What a hand encloses is hand, and grey lumps beside the waist go. This base is refused when, from the front or behind, the dummy's grey hand shows beside the drawn one or more than two hands show.
A layer that no view shows is still on the figure and `open`: change its `parts`.

Under `work` lie `2-layers/ID/` with `without_VIEW.png`, `seen_`, `covered_`, `removed_`, `changed_`, `shadow_` (the piece's own shade, multiplies) and `labels/VIEW/`, then `3-base/` with `base_`, `cut_` and the large `head_`.
In the base the dummy is laid in below the neck, the ground is wiped, the grey neck above the collar line becomes skin. The middle skin colour of all views leads.
`2-layers/_work/peel.json` records seeds, numbers and faults of every try.

The label step needs SAM 3 and the picture step Klein. `PEEL_THROUGH` puts a command in front of every card job, for computers with their own turn rules.
Grown figures only.
