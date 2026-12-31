# layerwork

Do one piece of work on one layer of a finished set and leave everything else as it is.

See docs/artpipe/LAYERS.md for the staged workflow. Modes: `eyewear`, `give`, `whole`, `hidden`, `under`, `gaps`, `shadow`, `give_to`, `back`. Lift a head and its covers with layerise rounds. Keep the head whole and give each accessory that moves with it `parent: "head"`; neck and collar stay on their own carrier unless the clothing should turn too. For glasses use do=eyewear with `layer: "head"`, `eyewear: "glasses"`, `eyewear_mode: "clear"` and a white `lens_mask` inside the rims: the paint seen through the lenses goes to the head and the frame opens there. Dark lenses take `eyewear_mode: "dark"`. Check each layer on magenta at 200% and turn the head a little both ways. For do=whole:
- Peels covers off the whole picture with two seeds (`seed` and `seed + 1`) instead of drawing on a cover-shaped card, so covers larger than the hidden thing do not stamp their shape onto it.
- Every rendered draft is saved with its numbers and notes in `candidates.png` and `work/whole/peel_state.json`; numbers are notes only and never discard a draft. Without `pick`, the default draft is used and marked `not looked at`; inspect `candidates.png` and re-run with `emptied` and `pick` (or `places`) without drawing again. `edit_model`, `prompt` and `drafts` ask for other models or your own sentence; all drafts of a call stay in the same saved state. do=hidden keeps its drafts the same way in `work/hidden`. `stop_at: "drafts"` with do=whole, hidden or under draws the drafts and leaves the set as it is; look, then go on with `emptied` and `pick`. For several parts, draft all of them in one job from the same set: the plan loads the edit model once for them and shows the loads under `model_loads`. Then finish them one after another, each on the set of the one before. A finished part that changed the place of a later draft is named in `look.txt`; draw that draft again if it does not fit.

```json
{"steps": [
  {"id": "wheel", "kind": "layerwork", "do": "whole", "layer": "wheel", "covers": ["crate"], "layerset": "set/layerset.json", "input": "picture.png", "stop_at": "drafts", "seed": 17},
  {"id": "door", "kind": "layerwork", "do": "whole", "layer": "door", "covers": ["ladder"], "layerset": "set/layerset.json", "input": "picture.png", "stop_at": "drafts", "seed": 17}]}
```
Add the other parts in the same way, run it, look at every `candidates.png`, and finish them in a second job with RUN as the first run:
```json
{"steps": [
  {"id": "wheel", "kind": "layerwork", "do": "whole", "layer": "wheel", "covers": ["crate"], "layerset": "set/layerset.json", "input": "picture.png", "emptied": "@RUN:wheel/work/whole/peel_state.json", "pick": "whole_2", "seed": 17},
  {"id": "door", "kind": "layerwork", "do": "whole", "layer": "door", "covers": ["ladder"], "layerset": "@wheel", "input": "picture.png", "emptied": "@RUN:door/work/whole/peel_state.json", "pick": "whole_1", "seed": 17}]}
```
The state lies in `work/hidden` for do=hidden and in `work_behind` for do=under, whose `pick` is `{"behind": "whole_1"}`. Without stop_at and pick every mode takes a draft by itself and marks it `not looked at`.
- Uses one learned alpha on the connected draft and recovers rim colours against the completed layers below. Each cover carries its own resting correction. Where they overlap, the cover in front carries the correction. New paint behind a named cover below the target becomes NAME_back and moves with the target.
- A bit of something behind that shows through an opening, such as a wall edge between spokes, comes off with small boxes in `exclude`, or in `openings` where it fills the opening. Pieces of another named thing go to it with `give_to`; the thing they came from is not redrawn there.
- In pixel art every cell has one owner. Border cells that clearly mix the thing with its ground take its colour or go to the layer behind, in that layer's colour. A rest layer keeps the source exact. Border cells in one colour (outline, highlight, glow, dither) and pale parts between dark lines stay with the thing and become numbered places: answer with do=gaps, drop or keep.
- Not covered in pixel art: cells that are not square, and a scale that is no whole number and was smoothed. A photo with a screen pattern can be read as pixel art: the answer names the cell size it read (`pixel_cells`), and `pixel_art=false` works on it as on any picture.
For do=gaps:
- The step only opens. The thing is cut out on the accepted picture without what stands in front. A whole opening is opened where that picture shows what the layers below hold, a cast shade aside. Where it shows something else, where nothing is known behind, or where the cutout holds the thing solid, the area becomes a numbered place and stays shut until you answer. Hair lines and specks are left alone. All else stays to the byte, but for a narrow soft edge along an opening. A small thing inside an opening that clearly differs from what lies behind stays with the thing. What is seen goes before what is drawn: a layer behind gets the seen paint where it had none, or solid paint a model drew. Its own paint and half clear paint stay; what the picture then lacks lies in a rest layer that hides when something moves. A place you keep stays kept, also in later cutouts.
- Places that may be openings stay solid and are numbered on openings/NAME.png (source beside picture behind, at least 200 px high). Places where no cutout holds the thing solid come first (about one in seven is the thing itself, mostly pale or evenly coloured stretches), then after a divider line places where a cutout shows the thing itself (about one in eight is an opening; unanswered places stay solid), or about half when no cutout ran, so look before you answer ALL. Open them in one call with `places: {"ALL": "drop", "P3": "keep"}` or ranges and lists (`{"P1-P25": "drop", "P3,P7": "keep"}`; a single number beats a range).
- Plain openings (spokes, railings, pickets, ladders, wrought-iron gates) work with the default Way A (cutout).
- Leave fine nets, lace, filigree and dense lattices unopened for 1.0 and record why. Keep the original layer when a comparison breaks threads or removes solid parts.
- Way C (one_draft, via compare=true or way=C) may be tried as an agent choice with neighbours/goes_too after looking at 200% zoom on green and moved.

One kind for all work on single layers, so that the caller decides what is worth doing and in which order. It is refused, with the reason and the set untouched, when another layer would change, when the pieces do not give back the layer, or when the picture at rest would change by more than one level of 255. A divided layer's name becomes the group of its pieces and keeps its joint and movement. Whole can complete a part beyond its cover when the learned outline reaches farther. do=back undoes the work on one layer.
For an accepted removal, find the target on behind, refine the outline with layeredge engine vitmatte_base (pixel_art=true for whole cells), and order that picture. Pass the resulting set as piece and name the covers in covers. The same front-group assembly restores the covers over this set and reports likely missing source paint outside their outlines.

## Example brief

```json
{"goal": "layerwork", "layerset": "$layerset", "input": "$picture", "do": "gaps", "layer": "wheel"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe layerwork --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `layerset` | `layerset` | Required | The set to work on. It stays as it is; the result is a new set. |
| `input` | `image` | Required | The picture the layers came from. |
| `before` | `layerset` | Optional | An earlier state of this set. The layer comes back as it was there and is then worked on again; what was done to other layers since stays. |
| `piece` | `layerset` | Optional | With do=give: the replacement set. With do=whole: the finished set found on the accepted behind picture, with the target visible and covers absent. |
| `mask` | `image` | Optional | With do=shadow: where the shadow lies (white). With do=whole: an optional saved alpha outline of the completed thing on the draft canvas, for CPU replay. |
| `depth` | `image` | Optional | Depth of the picture, near is white. Without it do=gaps estimates one on the CPU. |
| `peeled` | `image` | Optional | With do=gaps: picture with a front cover removed. |
| `behind` | `image` | Optional | With do=gaps, do=whole or do=under: an emptied picture, such as the chosen behind draft for a joint. |
| `from_candidates` | `json` | Optional | With do=gaps: work.json from an earlier compare=true run, to pick way and place overrides without re-running models. |
| `emptied` | `json` or `metadata` or `directory` | Optional | With do=whole, hidden or under: path to a previous peel_state.json (or its folder, work/whole, work/hidden or work_behind) to take another draft without a card. The whole outline can be refined as well. SAM 3 and the learned matte still run unless you supply the whole alpha in mask. |
| `regions` | `json` | Optional | With do=whole: regions.json of stop_at=regions, so the drafts need no SAM 3. |
| `outline` | `image` | Optional | With do=whole and emptied: outline.png of stop_at=outline, so only the matte is left to do. |
| `lens_mask` | `image` | Optional | With do=eyewear and clear lenses, give white inside each lens rim on the same canvas. |
| `stop_at` | `str` · `"regions"`, `"drafts"`, `"outline"` | `null` | drafts: with do=whole, hidden or under, draw and save the drafts, leave the set as it is and wait for your choice; go on with emptied and pick, which draws nothing again. regions and outline: with do=whole, the SAM 3 stages before the drafts and on the chosen draft. The plan sets them itself to load each model once. |
| `do` | `str` · `"eyewear"`, `"give"`, `"whole"`, `"hidden"`, `"under"`, `"gaps"`, `"shadow"`, `"give_to"`, `"back"` | Required | Work to do on the layer: eyewear, give, whole, hidden, under, gaps, shadow, give_to, back. |
| `layer` | `str` | Required | Name of the layer to work on, as in tree.json. |
| `along` | `list` | `null` | Names of other layers that belong to the same thing. They are joined to the layer first, such as hair, ear and nose to a face. |
| `say` | `str` | `null` | In plain words what the thing is or what really lies there. Say it differently to have the work done again. |
| `finder` | `str` · `"cpu"`, `"sam3"` | `null` | With do=shadow: how the shadow is found. sam3 when left out. |
| `covers` | `list` | `null` | With do=whole: covers to remove, front to back. A named cover may sit behind the target. Every cover must name a layer of the set. Each entry is a layer name or {layer/layers, say/words, box/boxes, belongs, behind}. Unnamed layers in front with paint inside the outline are proposed as covers. Parts of the thing and layers explicitly linked to it stay on. |
| `cover_preview` | `bool` | `false` | With do=whole: only show covers_sheet.png and work.json on CPU. Use leave_covers after looking. |
| `leave_covers` | `list` | `null` | With do=whole: layer names of covers over the thing to leave on instead of taking off by default. |
| `behind_say` | `str` | `null` | With do=whole: in plain words what lies behind the cover. With do=under: describe what lies behind the moving part. The words and painted-hole drafts are offered together (`thing \| belongs \| behind`). |
| `belongs` | `str` | `null` | With do=whole: what belongs to the cover (shadow, strap, reflection) and leaves with it. |
| `edit_model` | `str` | `null` | With do=whole, under or hidden: Model of the drafts that take something away: klein-4b (default), klein-base-4b, klein-9b, flux3-klein (FLUX.3 under the conditional FLUX Kommunity License), qwenedit. Only the model you name is used; flux3-klein wants your own long `prompt`. |
| `prompt` | `str` | `null` | With do=whole, under or hidden: Your whole sentence for the draft, sent as it is instead of the built "Remove ...". Drawn on the whole unmarked picture with two seeds. |
| `drafts` | `list` | `null` | With do=whole, under or hidden: Several asks in one call, all on one sheet: [{"edit_model"?, "prompt"?, "for"?}]. Without `prompt` the built sentence is used. `for` names the removal where one call has several (a cover layer, or cover, behind, opening or a layer of behind_parts). |
| `redraw` | `str` | `null` | With `emptied`: "failed" draws again only the asks whose model failed in those saved drafts, with their own model, sentence and seed, and adds them to the sheet. |
| `parent` | `str` | `null` | With do=under: carrier or covering layer name that the turning layer hangs on or moves under (overrides or fills tree.json). |
| `parent_along` | `list` | `null` | With do=under: other layers joined into `parent` first (for example pieces of a coat or body). |
| `cover` | `str` | `null` | With do=under: layer name in front at the joint (either parent or layer). An order change must preserve the resting picture. |
| `about` | `list` | `null` | With do=under: pivot [x, y] or [x, y, half] in pixels that the layer turns about (overrides or fills tree.json). |
| `range` | `list` | `null` | With do=under: turning range [lo, hi] in degrees (overrides or fills tree.json). |
| `joint_kind` | `str` · `"cover"`, `"divided"` | `null` | With do=under: optional override (`cover` or `divided`); when omitted, measured from pixels and geometry. |
| `cover_say` | `str` | `null` | With do=under: plain words for removing the cover over the joint (`thing \| belongs \| behind`); runs layer_fill_shared.fill_behind with draft_join and saves all 1:1 candidates. |
| `behind_parts` | `object` | `null` | With do=under: per-layer plain words (`{layer_name: 'thing \| belongs \| behind'}`) for completing non-background layers of the same subject covered by the moving part (e.g. apron behind bowl, post behind brace), removing only the held or attached part through layer_rounds.lift. |
| `opening_say` | `str` | `null` | With do=under: plain words for an opening interior behind both parts (mouth, beak, chest, bag); runs layer_fill_shared.fill_behind and adds a dedicated opening layer behind both parts. |
| `shadow` | `str` · `"layer"`, `"fixed"` | `null` | With do=under: layer separates the moving part's cast shadow as Multiply. fixed keeps existing casts on their receivers. |
| `cutout_second_look` | `bool` | `true` | With do=under: use shared cutout.dual_matte (feynobg + pixelmatte) to outline cover-removed drafts. |
| `way` | `str` · `"auto"`, `"cutout"`, `"one_draft"`, `"A"`, `"C"` | `null` | With do=gaps: candidate way to take: cutout/A (unwatched default) or one_draft/C (one plain-ground draft). |
| `compare` | `bool` | `false` | With do=gaps: build A and C side by side into ways.png and candidates/ while returning unwatched A as layerset. |
| `neighbours` | `list` | `null` | With do=whole: words, boxes or points of nearby things in the emptied picture that must stay off this layer. A word that names a layer means that layer; else SAM 3 looks for it, and what it does not find is only noted. With do=gaps: regions ([x0,y0,x1,y1] or {box\|mask, way, feather}) taken from another way. |
| `include` | `list` | `null` | With do=whole: words, boxes or points for a missing piece of the thing. |
| `exclude` | `list` | `null` | With do=whole: words, boxes or points for a wrong piece to take off the thing. |
| `pick` | `str\|object` | `null` | With do=whole or hidden: candidate ID from candidates.png, or {candidate, places: [{box, candidate}]} to take another candidate for one place. With do=under: map of {cover\|behind\|opening\|layer_name: candidate_id_or_index}. |
| `goes_too` | `list` | `null` | With do=whole: words or regions to remove with the cover, such as its shadow. With do=gaps: regions ([x0,y0,x1,y1] or {box\|mask, feather}) that leave the layer smoothly. |
| `stands_on` | `str` | `null` | With do=whole: the surface the cover stands on, kept in the removal draft. |
| `show_target` | `str` · `"words"`, `"hole"`, `"both"` | `null` | With do=whole: draft the removal with words, a painted hole, or both (the default). |
| `matte` | `str` · `"vitmatte_base"`, `"pixelmatte"` | `null` | With do=whole: one guided matte for the entire object on the cover-hidden picture. Defaults to vitmatte_base. |
| `places` | `object\|list` | `null` | With do=gaps: answers to the numbered places on openings/NAME.png of layerise, {"ALL": "drop", "P3": "keep"}, or ranges and lists such as {"P1-P25": "drop", "P3,P7": "keep"} (a single number beats a range). drop opens the place, so that the ground shows. Places without a cutout solid come first (~1 in 7 is the thing itself), then after a divider places a cutout holds solid (~1 in 8 is an opening; unanswered stay solid), or ~half with no cutout, so look before you answer ALL. No model runs. With do=gaps or do=whole: per-place overrides ([{box\|mask, way, feather}] for gaps, or [{box\|mask, candidate, feather}] for whole). |
| `openings` | `list` | `null` | With do=whole: words, boxes, points, or masks naming real openings inside the finder's sure core that the cutout model may open. |
| `give_to` | `list` | `null` | One-line pixel ownership fixes [{to, point\|points\|box\|boxes\|piece\|mask, from?, tolerance?}] applied before the work (or standalone with do=give_to). |
| `pixel_art` | `bool` | `null` | Leave out: the picture itself says whether it is pixel art and how large a cell is. true or false wins over that. In pixel art every cell of a layer is one colour, and is there or is not. |
| `eyewear` | `str` | `null` | With do=eyewear, name the separate layer carried by the head. |
| `eyewear_mode` | `str` · `"clear"`, `"dark"` | `null` | With do=eyewear, clear uses lens_mask to transfer the seen paint to the head. Dark stays whole. |
| `seam` | `str\|num\|list\|object` | `"auto"` | For whole, under and hidden: seam between source and draft ('auto', 'off', pixel width, [x0,y0,x1,y1] box, mask path, or {band}). |

## Outputs

Primary file `layerset.json` via `python+comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `layerset.json` | `layerset` | Yes |
| `layers` | `directory` | Yes |
| `masks` | `directory` | Yes |
| `composite.png` | `image` | Yes |
| `tree.json` | `json` | Yes |
| `look.png` | `image` | Yes |
| `look.txt` | `text` | Yes |
| `work.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| Unknown | 8192 | 32 | 45 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Look at look.png: every piece whole and clean on its ground, nothing left out, movement at the right place. look.txt says the same in words.

Use `./art describe layerwork --full` for integrity overrides.
