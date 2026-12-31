# layerise

Take a picture apart into whole, movable layers: things are lifted from front to back and what lies behind each is painted.

Follow the [scene guide](../../../../docs/artpipe/LAYERS.md) from naming the things to export. It includes [clothing and things worn or held](../../../../docs/artpipe/LAYERS.md#clothing-and-things-worn-or-held).

Things are lifted from front to back. After each round the place behind them is painted, so what a cover hid is completed before it leaves itself. To lift one thing already removed by an accepted `edit` (`operation: "remove"`), pass `input` (picture before), `behind` (accepted candidate, e.g. `@STEP/candidates/whole_1.png`), `mask` (that candidate's join mask `@STEP/candidates/whole_1-removed.png`, or `@STEP/removed.png` for the picked candidate), and optional `layer` name: this calls `layer_rounds.lift` and `layer_rounds.finish_stack`, returns the lifted layer and cleaned background, saves `behind_plates/<layer>.png`, and writes numbered closed-gap candidates to `openings/<layer>.png` for `layerwork do=gaps` with `places`. To chain several garments into one set, pass the previous lift's `layerset` and set `input` to its background (`@s1/layers/000_background.png`); the new layer lands above the new background and below earlier layers untouched. Seen pixels always stay the picture's own, and the stack at rest equals the picture within 1 of 255. Rounds still take each lifted thing's cast shadow out of the ground beneath it, and write a per-pixel Multiply shadow layer marked `rest_only: true` in `layerset.json` and `tree.json`. That resting layer is right only at the old place so the stack puts the picture back together at rest: it does not move with the thing and is switched off whenever the thing moves. To get a shadow that can move with its thing, run `layershadow` (`engine=joined_edit` with `plain_plate`) and pass the finished result in `shadow_layers`: it is added beside the resting layer as `moved_only: true` (hidden at rest and named `(when moved)` in exports), so the resting picture stays exact and the moved picture shows only the movable shadow.

Thin details and nested parts can be missed or torn, and the hidden paint can be wrong even when the visible cut is good. Review the split in rounds:

- **Before.** Run `layerfind` and read its numbered sheet and `questions`. Name in `elements` whatever must move, be swapped or be seen past on its own. When you have named every movable thing, set `only: true` in the search. Other scenery then stays on one ground layer. Correct the proposal with `changes`: join what always moves together, split what does not, and hand over its `tree.json` as `tree`. `order` in find.json says who was taken to lie in front of whom and what the picture did not settle. layerise writes the same to the run's log and steps/order.txt before it paints. steps/before.txt and the log also say what covers a named thing without being named itself, also the fingers of a named person on what they hold: put the entry given there into `elements`, or the part behind it is missing. A named thing leaves in a round before its carrier and before a named thing behind it, with four drawings, so what lies behind it is painted. On a person that happens by itself only where one garment goes on at both long sides, as beneath the strap of an apron. Elsewhere name the garment beneath, as in {"say": "belt", "over": "shirt"}: the finder must see it there. Without that a worn thing stays on, whatever its `role`, `front` or a `redo` says, and the question `worn` says so. What lies beneath the innermost clothes is the work of [the character way](../../../../docs/artpipe/SIX-STEPS.md). Hands, glasses, hats and held things may leave with role `item`. `./art plan` then says how many rounds, edits and seconds of card time this needs.
- **After.** Look at every layer alone, on a colour that is not in the picture, and at what lies under it. Move it as far as your use will. `open` in report.json names each place the checks still find wrong, but they do not see everything: paint can be believable and still untrue.
- **Behind the things.** There are four drawings of what lies behind each large thing, and two behind each group of small ones, in steps/rounds/choice. Each saved drawing has Source base and Draft base on its comparison sheet. Use the candidate ID ending in _draft_base for Draft base. Draft base is taken without a pick. It takes the changes connected to the lifted outline, including its shade and reflection. Use the ID without _draft_base for Source base. Give your choice in `picks`, with `resume` of the round before. The same `resume` goes on after a stop.

For a whole scene set `review_rounds: true`, look, answer, and let only then the next round begin. The run draws one round and stops before anything is accepted. `review_round` in `report.json` has a sheet of the drafts for each thing, the things lifted before on a plain colour (`lifted`) and each of them and its parts moved aside over the new ground at 200 % (`moved`), and answers to copy:

- `take`: `resume` with `picks` for each thing, each with the `sheet` sign it was chosen on. The round is finished from the saved drawings and the next one is drawn.
- `again`: `resume` with `again: [{"round":2,"thing":"man","say":"the bare plaster wall goes on"}]`, or a `seed`, when no draft is right. Say what really lies there.
- `back`: `resume` of an earlier checkpoint drops every round after it and keeps those before.

A draft goes behind the others and names it in `marks` when it shows a thing of which the source has no pixel, or lost a large thing that nobody named. When all drafts of a thing make something up, the run stops there even without `review_rounds`. Without it the run otherwise goes through, and the report says which rounds nobody looked at.

Regions where the draft disagrees with the source in hue or texture stay visible as numbered paint. Use `resume` with `give_to: [{"piece":3,"to":"basket"}]` to put one on a still-standing layer before the next draft. The original outlines and earlier draws are reused. If a cast has competing owners, it stays in the ground and the round report links a separate cast review sheet. Name the caster with an `of` field on the shadow row in the proposal, or with `shade` in any of the next `picks`.

A thing nobody owned that left together with a named one, such as a can on a bench or a pillar beside somebody, is a layer of its own beside it, `beside_THING_1`. `whose` in the report gives it a number and a sheet: `resume` the checkpoint named there with `give_to` for its owner, the ground it stays with, or a better name. Loose pixels are neither a layer nor a question: those touching the lifted outline go with it and detached ones stay as source paint.
- **Again, only what failed.** `redo` with the `layerset` paints one hidden part anew, and `say` tells what really lies there. A wrong edge or a missing thing is a matter for `changes` or `elements`, not for another seed.
- **Something new behind.** `new` in the report shows with numbers what a round laid bare and no name covers, each with an `add` line. Give `resume` of that checkpoint with the line in `elements`. With `review_rounds` the run then stops before it draws and `questions/added.png` shows the outline: red round what the source shows, blue round what is paint.

### Correcting a proposal

Put these examples in the `changes` list, using names from your own tree. For `add` or `split`, a grayscale mask file has the picture's dimensions and white where the layer owns pixels. The masks may also be previous image outputs such as `@masks/left.png`.

```json
[
  {"add": "street_lamp", "say": "street lamp", "mask": "lamp.png"},
  {"join": ["rock_left", "rock_right"], "name": "rock"},
  {"split": "trees", "into": [{"name": "oak", "mask": "oak.png"}, {"name": "birch", "mask": "birch.png"}]},
  {"drop": "scrap"},
  {"set": "door", "parent": "house"},
  {"front": ["oak", "house"]}
]
```

With `resume`, `{"set": "door", "say": "open wooden door leaf"}` tells the painter a better word. Add `"mask": "door.png"` for a better outline, or `"find": {"words": "door leaf", "box": [40, 60, 90, 400]}` to have it looked for again. A thing that has left is not changed: the message names the checkpoint before its round.

`front` names the front layer first. Use `at: [x0, y0, x1, y1]` to record where you saw the overlap. The caller's order wins over an inferred reverse order.

What still goes wrong: things nobody named stay in the background. Whole-scene splits can fail on busy pictures: thin things (whiskers, stems, letter outlines, railings, pipes) get lost or bring background along, nets, lace, lattices and see-through things are not separated, and nested things inside things can tear apart. Hinged doors and gates work while lattice sails do not. When a large thing is taken off together with small ones, the model may leave it standing. A new thing in nearly the old shape is not noticed where the old one hardly stood out. Hazy far ground can be called smeared though it is right. A hair or thread that the cutout does not show can stay on the ground, and where the cutout took a neighbour along, or only a part of the thing, ticks of a patterned wall can hang on the rim: look at the rim alone and at the old place after a move. People lifted in rounds come apart at their joints automatically unless `parts` sets them to `"whole"`.

**Figure profiles.** `profile: coarse` or `rig` divides a figure into parts by the older chain (layerfind, layeredge, layerorder, layershadow, layerfill, layerclean, layerexport; each keeps its files under steps/). The scene behind the figure is then one shared plate. Inspect every layer at each stage of this chain.

**Edge matting (`matte: "pixelmatte"`):** Aimed at hair, fur, leaves, threads and thin lines. It often fails on lace, sheer cloth, nets and gaps that still show the old background, and performs worse than auto on hard edges. Do not use it for layers that fill the canvas. Inspect each result before use. It needs 15 GiB of free main memory.

If a carried object should move separately, add an element such as {"name":"cloth","prompt":"the cloth held by the keeper","carried_by":"figure"}. In rounds it moves with the thing named in carried_by. In the figure profiles a confirmed mask takes its pixels out of the other layers, and without one the report warns and the item stays as found.

### Parts of things that move

Name each part that moves as an element of its own, with what carries it (`part_of`) and how it moves there (`joint`). It leaves in a round before its carrier, so the drawings complete what lay behind it. Its place and motion go into `tree.json`, and `moving/NAME_turned.png` shows it at both ends of its range at 200 %. Look at every sheet, the worst place first. Where a joint is wrong, `resume` the last round with `elements` of only `name` and `joint`: nothing is drawn again.

```json
[
  {"name": "leaf", "say": "door leaf", "part_of": "frame", "joint": {"kind": "hinge", "plane": [[766, 472], [766, 1279], [652, 1219], [652, 500]], "range": [-22, 60], "front": "rest"}},
  {"name": "boom", "part_of": "crane", "joint": {"kind": "turn", "at": [512, 440], "range": [-15, 15], "front": "rest"}},
  {"name": "wheel", "part_of": "crane", "joint": {"kind": "turn", "plane": [[354, 190], [434, 190], [434, 324], [354, 324]], "range": [-180, 180]}},
  {"name": "hook", "part_of": "boom", "joint": {"kind": "swing", "at": [1034, 55], "range": [-15, 15], "tied": {"to": "boom", "values": [[-15, 15], [0, 0], [15, -15]]}}},
  {"name": "stay", "part_of": "crane", "joint": {"kind": "rope", "at": [487, 205], "to": [995, 52], "tied": {"to": "boom"}}}
]
```

- `behind`: the empty ground behind it in your own words, such as "the dark passage with its bare back wall, quite empty". Say it for a leaf and for its frame: without it a door is easily drawn again.
- `kind`: `turn` or `swing` about `at`, `hinge`, `slide` towards the point `to`, or `rope`. All but `front` and `at` is the motion as in [LAYERS.md](../../../../docs/artpipe/LAYERS.md#5-give-moving-things-their-parts). 0 is the picture as it is and `range` counts from there. Degrees run clockwise; a positive hinge angle brings the free edge nearer.
- `plane`: four corners of a rectangle on the part's own surface, in order round it. For a hinge the first two lie on the line where the leaf meets its frame, its thickness included, or a crack opens there; put the other two on the drawn slanting edges, because they alone say how the leaf stands. For a wheel seen at an angle take the square round its rim.
- `front`: `part` lies on its carrier, such as a wheel. `rest` goes in beneath it, such as a leaf in its frame or a boom beneath a cab: the part then runs on there as far as its motion needs. What lies behind such a part must be a thing of its own: name it, and say `{"front": ["crane", "rear_box"]}` in `changes`.
- `tied` makes a part follow another. A `rope` turns and stretches so that `to` stays on what moves; give its two ends.
- Join what moves as one first: `{"join": ["leaf", "strap", "handle"], "name": "leaf"}`. Where the finder misses a part, take its mask from `segment` with a box and points, and `add` it.

### Limits of people in parts

From the people looked at so far:

- Each side of a joint turns as a stiff piece. Turns up to 15 degrees either way were looked at, larger ones were not. A raised arm or a deep fold can keep a small step at the joint.
- Shoulders and hips were often not found where clothes hide them. The part then stays on the trunk until you give its `joint`.
- A limb hidden by the body or by a thing is made up, and may be thinner than the seen part or hang another way. Look at it before you uncover it.
- Paint under a joint is plain cloth without folds. It is meant for the turn, not for hiding the limb.
- A cloth held in front of the clothes, or armour, can stay on the person. Lift it by its own mask instead.
- A second hand on a held thing can stay on the thing, and a strip between the legs can stay on the trunk.

## Example brief

```json
{"goal": "layerise", "input": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe layerise --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Optional | Picture to take apart. Needed unless a finished layer set is given with `redo` or `shadow_layers`. |
| `behind` | `image` | Optional | Accepted picture after an edit removal. Give with `input` (before) and `mask` (removed.png) to lift the removed thing through layer_rounds.lift without running SAM 3 or an edit model. |
| `mask` | `image` | Optional | Join outline of everything that left (@STEP/candidates/<id>-removed.png for an accepted candidate, or @STEP/removed.png for the picked one). Used with `input` and `behind`. |
| `tree` | `json` | Optional | tree.json of a layerfind run, after you looked at it. Its masks are read from the same folder. Without it the proposal is made and used as it is. |
| `resume` | `json` or `metadata` | Optional | Go on from a finished round of an earlier run on the same `input`: its file steps/rounds/NN.json, which is kept after every round, also when the run was stopped (00 is the plan before the first). Found things, the plan and the number of rounds come from there, so leave out tree and rounds. `elements` here are new things, looked for in the picture that round left, and `changes` correct what still stands. Both come into the rounds that follow, and what was lifted stays as it is. Other settings, including look, carry over unless you supply a replacement. A new picks entry replaces only the choice for that round and thing. |
| `layerset` | `layerset` | Optional | A finished layer set whose layers `redo` paints again, beside whose resting shadows `shadow_layers` attaches movable shadows, or onto which a pair lift (`input`, `behind`, `mask`) chains (background must equal `input`). |
| `settings` | `image` or `json` | Optional | File that carries the picture's generation settings when the picture lost them: the original download, or a JSON Civitai image record. |
| `layer` | `str` | `null` | Name of the lifted layer when lifting from `input`, `behind`, and `mask` (defaults to `lifted`). |
| `over` | `list` | `null` | With behind and mask of a removed garment: what lay over it, by the numbers on the sheet of that removal, or in words where it has no number. Drawings show the picture without those things, and the garment gets the cloth beneath them from the best one. Everything the picture shows of it stays the picture's. The numbered cover-places.png sheet compares the same place in every draft at 200%. An opening narrower than the overlap strip closes if it touches the cover and the drawing bridges it. |
| `pieces` | `object` | `null` | With behind and mask of a removed garment: answers to the numbered sheet questions/pieces.png of an earlier lift, with the sign printed on it: {"sheet": "1f3a90c2", "N1": "drop"} for what is none of the garment's, take for what is. |
| `elements` | `list` | `null` | Names of things that must come apart, in your own words: every one is looked for. An entry can name who carries it in carried_by: it then moves with that thing. stratum says what lies in front (front, back or none) where you know it; over names the garment beneath a worn thing; part and parent say what belongs to what. |
| `only` | `bool` | `false` | With elements and no tree, look only for the names you supply and keep everything else as one ground. When passing a tree, use only in layerfind. |
| `source_prompt` | `str` | `null` | The prompt the picture was made with. Its nouns are looked for too. |
| `changes` | `list` | `null` | Your decisions about the proposal: add, join, split, drop, set and front, one verb an entry. With `resume` they hold for what still stands in the picture. |
| `whole_held` | `bool` | `null` | Rounds: what hands hold is completed when it leaves, unless this is false. Two drawings (two more where those lose it) show it alone, its hidden part comes from the best one, and the note held says which pixels are made up. With false it keeps the gaps the fingers left. |
| `review_rounds` | `bool` | `null` | Look at each round before it counts. The run makes the drawings of the next round and stops: review_round in report.json has one sheet of all that waits, a larger one for each thing, the round before as layers, and steps/answer.json is the next step to send. Nothing goes into the picture that you did not choose. Resume with picks, and the round is finished and the next one drawn. Loose paint and doubtful shade are asked at the same stops, for whose. Without review_rounds the run goes through and says which rounds nobody looked at; it stops only where every drawing of a thing made something up. |
| `openings` | `str` | `"auto"` | auto or ask. A numbered place in a thing is opened where it mostly shows the ground beside it, shaded or not, and an edge runs round it; `opened` in the report names them. What a cutout holds solid stays solid. With ask all of them stay solid until you open them with layerwork do=gaps. |
| `again` | `list` | `null` | With resume, have a thing of the next round drawn once more: say what really lies behind it, in your own words, or give another seed. Name only the empty ground, such as the bare grey concrete floor, quite empty: a thing or an action in the words is drawn. A new seed keeps the words given before. An entry without both goes back to the first drawings, which cost nothing then. |
| `give_to` | `list` | `null` | With resume, give a numbered piece on the previous round’s sheet to a thing that still stands (`to`), or a layer of its own under a new `name`, which it keeps through all later rounds. |
| `whose` | `object` | `null` | With resume, whose each numbered place on the sheets of a stop is: S1, S2 and so on for a blue outlined shade, the plain number for a piece of paint nobody named. The name is a thing that still stands, or ground for whatever surface lies there. Without an answer it stays in the ground. |
| `rounds` | `int` · 1 to 30 | `null` | Most rounds to paint, 8 when left out. With 1, lift the first round and leave everything else on one ground layer. More rounds complete every cover of a crowded place by itself and cost more card time: about 15 s for each drawing, four for each large thing of a round (three at most) and two for each group of up to six small ones. |
| `picks` | `list` | `null` | Your choice among the drawings of what lies behind a thing, after you looked at them (steps/rounds/choice, also in the report under rounds, tries, file): whole_1, whole_2, tight_1 or tight_2, with _own behind it where the picture's own model went over that drawing. Small things leave in groups that lie near each other, small_things_1 and so on, with whole_1 and tight_1 only. Give it with `resume` of the round before; later rounds are painted anew on it. Every answer holds until you change it, also when you go back a round, so one new entry is enough: review_round.answer lists all of them. take ask forgets a pick and shows its sheet again. Without a choice the best fitting connected draft-base answer is taken and the place is named as not looked at. No drawing is ever held back: what the checks measured stands beside it as notes. The same list answers two other places the report names: for a held thing itself, alone_1 to alone_4 take that drawing of its hidden part and seen leaves it as the picture shows it; for a place T, joined and apart say whether two pieces in line are one thing. `sheet` is the sign printed on the sheet you looked at. When the drawings do not match that sheet, nothing is taken and the run stops with the fresh one. Every resumed drawing pick needs it; picks given before the first sheet and choices about held or torn parts may omit it. On a single lift with over, places maps the numbers in steps/choice/cover-places.png to drawing IDs or seen. A plain take applies to all places. Where the sheet asks with a blue line whose a shade is, say it in the same entry: `shade` with the name of the thing or the ground it belongs to, or for several places a list like [{"at": [40, 300, 220, 360], "of": "woman"}]. It leaves with that thing, in this round or a later one. |
| `parts` | `object` | `null` | Rounds only. How a person or another body that has left the picture comes apart. A person: head, trunk and limbs, each turning at a joint the picture shows. Without an answer every part with a joint comes apart, and people/NAME_parts.png shows them with numbers, names and joints. What lies over the body gets a drawing of what is beneath it: people/NAME_drawings.png shows them, and the first is taken. Beneath legs, and arms over the trunk, it is often wrong (an extra leg, a second sleeve): take another or say "stay". Say "whole" for a person who stays one layer, or name parts as on that sheet: "stay" keeps a part on what carries it, {"with": NAME} joins it to another part, {"joint": [x, y]} moves its joint, {"front": "part" or "rest"} says which side lies over the other there, {"take": 2, "sheet": SIGN} takes another drawing, and {"seed": 18} or {"behind": what is beneath in words} draws anew. For a thing held in a hand {"whole": {"take": 2, "sheet": SIGN}} takes another drawing of it without the hand. Give it with `resume` of the last round. For a body that is no person (animal, robot, puppet, toy) name what it is `made_of` and its parts, each with `say`, `box` or `points` to find it, `joint` {"at": [x, y], "kind": turn, swing, slide or hinge, "range": [lo, hi]}, and optionally `part_of` another part and `behind`: {"cat": {"made_of": "short grey fur", "head": {"say": "cat head", "joint": {"at": [945, 690], "kind": "turn", "range": [-15, 15]}}}}. The body leaves whole, may be given from the start, and gets the same sheets and answers. Tried on one cat: head and tail turned with small flaws at the joint, front legs badly. Robots, puppets and toys are untried. For a door, a wheel or a sail that covers much of its carrier, use `part_of` and `joint` in `elements`. |
| `redo` | `list` | `null` | Layers to paint again, with what really lies hidden there. All other layers stay byte for byte. |
| `shadow_layers` | `object` | `null` | Rounds only. Map of thing name to a finished layershadow result (layerset.json or its folder), e.g. {"cat": "@sh_cat"}. Adds the movable shadow (moved_only, hidden at rest and named "(when moved)" in exports) beside the thing's rest-only Multiply shadow so the resting picture stays exact and the moved picture shows only the movable shadow. Can be given with input, resume, or a finished layerset. |
| `look` | `bool` | `true` | With true (the default) check for people and animals the paint added and look for things that came into view. false skips both searches. |
| `seam` | `str\|num\|list\|object` | `"auto"` | For rounds and redo: auto for connected draft paint, off for the hole alone, or a width, box or mask. |
| `pixel_art` | `bool` | `null` | Keep hard binary edges and nearest resampling for pixel art. Leave out to measure from the picture. |
| `profile` | `str` · `"coarse"`, `"rig"` | `null` | Leave it out for rounds, the way for scenes, objects, interiors and illustrations: people come apart at their joints automatically (or stay whole with parts: {NAME: "whole"}). coarse and rig divide a figure into parts by the older chain, whose scene behind the figure is one shared plate. |
| `shadows` | `str` · `"layer"`, `"remove"`, `"none"` | `"layer"` | Figure profiles only. Cast shadows on their own Multiply layers, removed, or not looked for. |
| `matte` | `str` · `"feynobg"`, `"birefnet_matting"`, `"birefnet"`, `"pixelmatte"`, `"outline_cpu"`, `"hard"`, `"none"` | `"feynobg"` | Figure profiles only. Edge matting engine (layeredge). hard keeps binary edges on opaque sources. outline_cpu estimates partial edge coverage. pixelmatte targets loose hair and fur. It fails often, see the limits in the text and check each layer. Both skip leftover moves, unmixing, speck moves and bleed unless requested. Use shadows=none for a binary stack. |
| `depth` | `bool` | `true` | Rounds: the depth of the picture helps to tell who lies in front of whom, before the first round and after each one, on the processor in about 8 seconds each. A clear outline and `changes` count more. Pixel art and flat pictures go without it, and so does a run whose depth weights are missing, which says how to install them. `spent` in report.json has its seconds. false leaves it out, and only the depth map of a given `tree` is used. Figure profiles always measure it. |
| `edit_model` | `str` | `null` | Edit model that paints in rounds and under covers in a single lift with over. Klein is the default. Name flux3-klein for FLUX.3 under the conditional FLUX Kommunity License. |
| `drafts` | `list` | `null` | On a single lift with over, asks for the covered cloth. Each entry can name edit_model and prompt and draws two seeds. All appear together on its choice sheet. |
| `cover_takes` | `list` | `null` | On a single lift with over, reuse original steps/choice crops from the same source and covers. Each entry has image, edit_model and optional seed. Mix models on the same sheet. With no drafts, only the saved crops are compared. |
| `fill` | `str` | `"auto"` | Rounds: auto (FLUX.2 Klein takes things away; where the picture names its own checkpoint, LoRAs, sampler, cfg and prompt and they are here, that model goes lightly over each drawing, which gives more drawings for `picks`), source (routes to the shared fill with the picture's own settings, and stops when that model is not here), klein (Klein alone) or cpu (no model: only a hint of the colours beside each place, which is named as unpainted). Figure profiles: auto / shared (FLUX.2 Klein shared fill), source (routes to shared fill with the picture's own settings), cpu (no model), or a registered engine. |
| `recipe` | `object` | `null` | Figure profiles only. Condition a model fill (`shared` / `source`, or another registered model engine; `cpu` is refused) on a generation recipe: engine, model, prompt, negative, loras ([{file, weight}], applied in order), seed, cfg, steps, sampler, scheduler, image_engine (sdxl, klein, zimage or anime: what generated the picture) and size ([w, h], the generation size). With `fill=source`, pass the picture or metadata file in `settings` instead of a hand-written recipe. |
| `fill_method` | `str` · `"auto"`, `"nearest"`, `"pushpull"`, `"telea"`, `"ns"` | `"auto"` | Figure profiles only. CPU fill method. |
| `extent` | `str` · `"given"`, `"hull"`, `"background"` | `"hull"` | Figure profiles only. Hidden shape rule. |
| `formats` | `list` | `null` | Exports besides the PNG stack, which is always written: psd, ora, parts. Omit for all, or use [] for the PNG stack alone. |
| `verify` | `bool` | `false` | Reopen the PSD and ORA in GIMP and Krita. |
| `leftovers` | `bool` | `null` | Figure profiles only. Before the fill, move the subject's glow, loose strands and contact shadow from the scene layers behind it to the subject, as thin opacity; the picture stays the same. Defaults off with hard or outline_cpu. |
| `unmix` | `bool` | `null` | Figure profiles only. Solve soft edge colours against lower layers (layerclean). Defaults off with hard or outline_cpu. |
| `specks` | `bool` | `null` | Figure profiles only. Move tiny islands under min_island pixels to the surrounding layer (layerclean). Defaults off with hard or outline_cpu. |
| `fringe` | `bool` | `false` | Figure profiles only. Drop faint unexplained edge pixels (layerclean). |
| `min_island` | `int` · 1 to 4096 | `16` | Figure profiles only. Speck size limit in pixels when specks is enabled (layerclean). |
| `bleed` | `int` · 0 to 16 | `null` | Figure profiles only. Pixels of colour bled under transparent edges (layerclean). Defaults to 0 with hard or outline_cpu and 2 otherwise. |

## Outputs

Primary file `layerset.json` via `python+comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `layerset.json` | `layerset` | Yes |
| `layers` | `directory` | Yes |
| `masks` | `directory` | Yes |
| `composite.png` | `image` | Yes |
| `export.json` | `json` | Yes |
| `report.json` | `json` | Yes |
| `steps` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| Unknown | Unknown | 256 | Unknown |

## Review

Open layers.psd or the layers folder: look at each layer alone and at what lies under it, move it as far as you need, then read `open` in report.json. Paint again with `redo` only what failed.

Use `./art describe layerise --full` for integrity overrides.
