# layerfind

Find layers by words with SAM 3, or propose visible parts of a figure or compound thing with Ming. Use the words finder and rounds for scenes.

See docs/artpipe/LAYERS.md for the staged workflow. Asks SAM 3 for your words, the nouns of the prompt and about 110 built-in words for things and surfaces, one mask per separate thing (with `only`, for your words alone). Every visible pixel then gets one owner: finds of one thing become one row, a word that only gathers other things goes, overlaps are settled by colour and depth, and what no word found joins the surface that runs on into it or becomes `unnamed` with a question. Pieces of one thing that a nearer thing cuts apart are joined when colour and depth agree. tree.json (artpipe.parttree/1) holds for each thing a sentence for callers that cannot see the picture (`say`), its role, carrier (`parent`), depth and what it lies `over`; `orders` says for every place where two things meet who is in front, by which sign and how surely. A thing in front here and behind there can be divided into NAME_front and NAME_back where those parts meet. `questions` are the doubts, each with a crop in questions/, the choices and what was taken without an answer. `look_again` names things worth a second look (`apart`), `offers` the splits and joins you may `take`. `round` names what nothing covers. Shadows and reflections are rows `of` their thing and take no pixels from the surface they lie on. elements.json carries the masks for layeredge and layerorder. With within and parts, layerfind instead looks for named parts inside elements already found (part_split). With profile it finds the parts of figures by a fixed schema.

## Place unowned paint

`NAME_rest` keeps paint whose part is unknown. In an `only` scene search, foreground outside the named outlines stays on the surface as numbered paint for review. Find numbered sheets and outlined crops in questions/rest/ and find.json. Each numbered piece has up to two placement offers. The report groups tiny flecks by rest layer.

In one CPU answer with within, pass `give_to` entries such as {"piece":3,"to":"coat"}, {"piece":4,"name":"reflector","moves_with":"wheel"}, or {"piece":5,"name":"saddle"}. Integers refer to the rest sheet; an L-prefixed ID selects a whole layer. When one numbered piece holds two or more things (such as neck and tie, or wrist and cuff), take it apart in a separate call with `name_pieces` entries such as {"piece":6,"words":["neck","tie"]}, then link or merge what remains with `give_to`. Unanswered paint stays with the figure and is marked not looked at.

For figures and compound things, use engine=ming with front-to-back elements. The last entry gets the whole canvas, so give the background role scene; when no entry has it, one is added, and find.json says so or which of your entries turned out to be it. Set group: true on a parent without pixels. Read preview.png and both take sheets. Keep engine=ming and pass within with rename, pick and give_to to revise the saved proposal on the CPU. Picks refer to names on the earlier sheet, and give_to uses names after renaming. Use a numbered piece alone or limit it with a box or mask. Give a piece its name and an optional parent to create a new part. The words finder can search for a word inside an existing part with within, element and parts on a separate call. Use the words finder and rounds for scenes. Pass the accepted tree.json to the shared layer tools for edges, seams and paint.

## Example brief

```json
{"goal": "layerfind", "input": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe layerfind --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Picture to layer (RGB, or RGBA with its own transparency). |
| `within` | `layerelements` or `json` | Optional | Earlier elements.json (or the tree.json beside it), or segment parts.json for named parts. apart needs layerfind's proposal. |
| `takes_from` | `json` | Optional | Reuse a Ming takes.json and its takes.npz for the exact same source and element specification. |
| `subject` | `image` | Optional | Optional source-sized grayscale outline of the whole subject for a fresh Ming proposal. |
| `profile` | `str` · `"coarse"`, `"rig"` | `null` | Only for the parts of figures by a fixed schema: coarse (main parts) or rig. Without it the whole picture is proposed; figures are then divided by partsplit or layerise. |
| `elements` | `list` | `null` | What you see in the picture and want apart, as names ("street lamp") or {"say": "the left lamp", "name": "lamp_l", "role": "object", "place": "left", "parent": "house"}. Name each thing with one or two words plus `place` or `at`, not a sentence listing what it carries or touches (good: {"say": "wicker basket", "place": "front"}; bad: "woven wicker basket with red and white checked cloth in the foreground"). `role` (scene, character, clothing, item, object, shadow, reflection, effect), `place` (left, right, top, bottom, front, middle, centre) or `at` ([x0, y0, x1, y1] in pixels) say which one is meant: such an entry takes one find and its name goes to no other. Two entries with the same words but another name, box or place stay two. `parent` the thing it belongs to, `part` which part it is, `stratum` whether it is front, back or none, `over` the garment that goes on beneath a worn thing ("shirt" for a belt), without which it does not come off a person; what you give decides, what you leave out is measured. The fields work in every language; the segmenter understands English best. Your own words matter most; the built-in ones are asked beside them unless `only` is set. What you name and it finds is never dropped for being small (down to 24 pixels) or drawn flat; `words` in tree.json says why one bears no row. |
| `only` | `bool` | `false` | Look for your `elements` alone, without the built-in words: quick when you want one or two things. All else of the picture starts as one row, `rest`. |
| `fallback` | `str` · `"auto"`, `"off"` | `"auto"` | Only with profile. auto: when the vocabulary finds nothing or leaves a salient foreground largely unexplained, look again with generic phrases (main subject, object), then use the saliency mask; off: vocabulary and caller elements only. |
| `instances` | `bool` | `true` | Several things of one word (chairs, cars, people) become one row each. Without profile that is always so, and false is refused; with profile, false joins them. layerise does not use it. |
| `tiles` | `bool` | `false` | Look a second time at four overlapping enlarged pieces of the picture, for small and crowded things. Only when true: it asks four times as much again. Without profile, a thing a piece shows as several becomes an offer to split it. With profile it adds extra candidate rows, so review rows with source tile:<source>. |
| `source_prompt` | `str` | `null` | The picture's own generation prompt, when known: its nouns (style, view and lighting words left out) are asked for too, as source prompt. |
| `vision` | `bool` | `false` | Also ask the configured vision endpoint (./art config --explain roles.vision) for nouns and look for them. |
| `apart` | `object` | `null` | Things to take apart, each with the words for its parts as plain single nouns: {"windmill": ["cap", "hub", "sail", "door"]}; an empty list asks only the built-in part words. Nothing is looked at a second time unasked: `look_again` in find.json proposes things with a reason (small, cut by the edge, perhaps two things in one outline). Each thing is searched alone and enlarged. Parts come as rows `of` the thing, faint ones with an `open` note. Say {"say": "pane", "role": "effect", "stratum": "front"} for what is seen through. With within, an earlier proposal is taken apart without a new search. |
| `take` | `list` | `null` | With within: offers of that proposal to follow, by id, like ["S1", "J2"]. S splits a thing into the pieces shown, J joins two, G makes one layer of small things left with their ground; all stand in `offers` of tree.json and on preview.png. Nothing is split or joined on such a guess unless you say so. Needs no card. |
| `review_rest` | `bool` | `false` | With within, prepare a saved proposal for rest review on the CPU. Its numbered crops and sheets appear in questions/rest/. |
| `name_pieces` | `list` | `null` | With within, search only the listed rest pieces and words to take apart a piece holding one or more unnamed things (e.g. neck and tie, wrist and cuff): [{piece: 3, words: [neck, tie]}]. Unmatched paint stays in its rest layer. |
| `give_to` | `list` | `null` | With within, place numbered rest pieces in one CPU call. Use {piece: 3, to: coat} to merge, {piece: 4, moves_with: wheel} to make a linked layer, or {piece: 5, name: saddle} to make a named layer. L-prefixed layer IDs, points, boxes and masks also select paint to move. |
| `small_size` | `num` | `null` | Small loose things, like pebbles on a path: how long one may be, as a share of the picture's longer side. Defaults to 0.06 for a whole-picture search. |
| `small_count` | `int` | `null` | From how many small loose things of one word on one ground they stay with that ground instead of a layer each. Defaults to 6 for a whole-picture search. The report names them, and `take` makes one layer of them. Things you name in `elements` always get their own; 0 gives every one its own. |
| `parts` | `list\|object` | `null` | Part names (or {name: phrase}) to find inside the within elements, on an enlarged crop of each (part_split). |
| `element` | `str` | `null` | Only split this element of within (default: every element). |
| `shadows` | `bool` | `true` | Only with profile. Also look for cast shadows on the ground around figures. |
| `engine` | `str` · `"sam3"`, `"ming"` | `"sam3"` | sam3 finds things by words. ming proposes the visible parts of figures and compound things. |
| `rename` | `object` | `null` | For a saved Ming proposal, rename parts simultaneously. To swap two names give both directions. |
| `pick` | `object` | `null` | For a saved Ming proposal, choose A or B by original part name. |

## Outputs

Primary file `elements.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `elements.json` | `layerelements` | Yes |
| `tree.json` | `json` | Yes |
| `masks` | `directory` | Yes |
| `find.json` | `json` | Yes |
| `preview.png` | `image` | Yes |
| `depth.png` | `image` | Yes |
| `questions` | `directory` | Yes |
| `offers` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 6000 | 8192 | 16 | 60 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Compare preview.png with the picture. Each thing you want to move has a number of its own, ground and sky hold nothing you want to move, and one thing is one number. Then answer the questions in tree.json. `not_found` in find.json names your words that got nothing (`words` says why): say those in other words or do without.

Use `./art describe layerfind --full` for integrity overrides.
