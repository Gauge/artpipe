# wardrobe

List what a drawn figure wears, outermost first, so that it can be undressed layer by layer.

Results vary from one input to the next. Look at each one before you use it.

The vision model of `./art config` sees the figure from the front, the left and behind and names every garment, plate, belt, pouch, pendant, pair of boots, the hair and the beard in everyday words, what each covers and how it looks whole. It is asked for the hands by name: gloves, gauntlets or bare. Left and right of one colour are one pair, two colours are two things.
The whole list is made three times with other seeds (`passes`), and what more than half of the passes say counts, thing by thing, pixel by pixel and for the order. A thing only one pass saw stays when nothing else explains its place, and is named. What wears nothing is said under `bare`: no garment is ever asked for to cover a part of the body.
Every thing is then looked for in all four views with SAM 3, in short jobs of its own, so this step holds no card itself. Each is searched by several wordings: the model's own, colour and thing, material and thing, the plain word. All their masks are kept and vote. Every pixel of the figure without face, hair and bare skin gets exactly one owner: a small thing wins over the large one it lies on, words that mostly show other things lose their weight, words far from where such a thing is worn do not count, measured from the chin that was found so that a large head does no harm, and colour decides where the words do not. What no word shows goes to the thing beside it that has its colour, or stays open when nothing is near. Two belts are told apart by height, or come off together. The finished marks are written with the list.
The outline is that of cut_VIEW.png beside the views, else a search. Bare limbs are those in the colour of the face and what the model calls the figure; in a drawing without colour a limb is bare only when no word for something worn fits it. A thing marked in one view and next to nowhere in another is looked for there by its colour, never from the front to the back.
At the end the model counts the hems of every thing that reaches the hips. When more than half of three answers see a shorter piece over a longer one and both are found in the mark, they become two layers, else it stays one and `open` says so.
The last question is what comes off by itself. Horns, a shell, a tail, wings, animal ears and a mane grow on the body: they leave the list, stand under `grown` in character.json with a mark of their own, stay on in every layer and go into the base. When `words` say that such a thing is worn, as a shield or a costume, it is a garment. A collar or cuffs of another cloth and the bow at the back of an apron go into the thing they are fixed to. Small jewellery is only named in `open`. Under a helmet, visor or mask that hides the whole face stands the plain grey dummy, and so it does under the gloves. Loose scraps of a mark go to the neighbour they touch.
At most two more questions follow in a pass. The model sees the mark of every thing with a number only and says what it shows: when that is another thing or several, it gives other words, and all vote again. There it also says which of two things that meet lies on top: that is stronger than any rule for the order. It also sees the places that no word explains, large, outlined and numbered, and says what they are. A place that is one thing marks it, also where no word finds it. What is still wrong is named in `open`, with the other things the mark shows, and the run goes on. A small thing in no picture is left out.
A band, pin, comb or stick in the hair is a thing of its own and comes off before the hair. `role` says in one plain word what a row is, such as mantle, bracers, collar, gloves, belt, strap, trousers or boots, whatever its name says.
By rule and measure follow order, kind, form and `take_off` of every row: what is seen beneath, where the grey body comes out, trousers that go on under a tunic or inside boots, hands that come out of gloves. A pouch comes off with its belt.
Last it is asked what every thing is like, in fixed words: `openings`, `binding`, `lies`, `over` and for bands `courses`, explained in docs/artpipe/PEEL.md. Later steps decide by these and never by a name. `over` is settled by the marks: what lies under a thing comes out at its edge. A word without a majority is left out and named in `open`. To correct one, write the row into character.json: a row with a wrong word is refused with the words it may have. The model gives no numbers.
character.json comes back with `layers` for `greybody` and `undress`. Layers somebody wrote are never changed. A list once made for this sheet and these words is used again on every restart, `again` or `./art character FOLDER --again 2-layers` asks anew, also after a repair of this step. Without a vision model the step says so and asks for them. wardrobe.json keeps the answer, and `undress` uses it to add what only comes to light while layers come off.

## Example brief

```json
{"goal": "wardrobe", "character": "$character", "sheet": "$sheet", "work": "output/six/example/_wardrobe"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe wardrobe --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `character` | `json` | Required | character.json with id, words, age and seed. Layers that already stand in it are kept as they are. |
| `sheet` | `directory` | Required | The folder 1-sheet with view_000, 090, 180 and 270.png. |
| `work` | `str` | Required | Folder under output/ for the masks that check the list. |
| `tries` | `int` · 1 to 6 | `3` | Questions to the vision model before the step gives up. |
| `again` | `bool` | `false` | Ask the vision model anew. Without it a list once made for this sheet and these words is used again. |
| `passes` | `int` · 1 to 5 | `3` | How often the whole list is made with other seeds. What more than half of them say counts, thing by thing and pixel by pixel. |

## Outputs

Primary file `character.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `character.json` | `json` | Yes |
| `wardrobe.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `cv2`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2000 | 20 | 300 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models sam3

## Review

Compare the list with the picture: nothing missing, nothing invented, what lies on top comes first.

Use `./art describe wardrobe --full` for integrity overrides.
