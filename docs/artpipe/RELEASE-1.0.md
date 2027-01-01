---
audience: caller
covers: [tools/artpipe/main.py, tools/artpipe/chain_recipes.py, tools/artpipe/registry.py, tools/artpipe/steer.py, tools/artpipe/broker.py, tools/artpipe/layerset.py, tools/artpipe/layer_steps.py, tools/artpipe/litsprite.py, tools/artpipe/repaint.py, tools/artpipe/vid2sheet.py, tools/artpipe/areas.py, tools/artpipe/held.py, tools/artpipe/capabilities/layerwork/, tools/artpipe/capabilities/layerexport/, tools/artpipe/capabilities/livesplash/, tools/artpipe/capabilities/videofill/]
verified: 7752c897f
---
# Capabilities and limits
Read when: choosing a workflow and checking which defects to look for

Artpipe runs AI art generation and tooling workflows for any project on your own computer. It generates pictures, layers, sprites, sound, video and 3D through a calling AI agent, by hand with `./art`, or in editable ComfyUI workflows.

Use `./art route GOAL` for model choices, settings and fit and `./art describe KIND --full` for a capability’s contract. The [caller guide](README.md) gives setup and execution steps. UI means user interface. [Editable ComfyUI templates](COMFY-WORKFLOWS.md) cover generation, editing, cutouts and enlargement.

JSON callers use `./art route GOAL --full` for detailed way rows and `./art describe KIND --full` for the complete field schema, defaults and nested options. For picture survey data use `./art describe KIND --field community_priors`, or append `--with-priors` to the full picture contract command.

## How often it works

Usable results out of all tries on fixed test wishes, judged strictly against what each wish had to show. Public pictures were chosen at random. Treat small counts as a hint.

| Work | Usable |
| --- | --- |
| Drafts with a well-chosen way; `enlarge`; `second_pass`, `finish`, whole-picture `recolour`, `portrait` | 8 of 10; 4 of 4; 3 of 4 each |
| Strict wishes by model: `krea2`, `klein`, `zimage` | 7, 7 and 5 of 8 |
| Strict wishes by community model: Juggernaut, WildCardX, FaeTastic, WAI | 2, 2, 0 and 0 of 8 |
| `outpaint`; `repair` of a scratch or stain; reading text with `textblock` | 6 of 6; 10 of 12; 4 of 4 |
| `sprite`, `fx`, `uikit`; `fontatlas`, `atlaspack`, `litsprite` | 4 of 4 each; 3 of 4 each |
| `pixel` from words, `autotile`, walk and run cycles; `materialset`, `vectorise`, `depth`, `detail` | 2 of 4 each; 1 of 4 each |
| `phototile`, `shadowproxy`, `layeredge` alone | 0 of 4 each |
| Add or replace a thing with `edit` or `repaint` | 15 of 25 public, 9 of 10 generated |
| Remove a thing with `edit` | 15 of 25 public, 10 of 12 generated |
| `cutout` of one subject | 10 of 25 public, 8 of 10 generated |
| Take one subject out of a touching group, generated pictures only | Klein 0 of 24, FLUX.3 10 of 10 |
| Take a whole public scene apart, 35 to 40 minutes a round over several rounds | 0 of 3 |
| Fill hidden areas of busy pictures at double size | 0 of 6 with Klein and with FLUX.3 |
| Lift clothes with `undress` or `wardrobe` | 3 of 10 at the first try |
| Turn a character with `refset` | 23 of 100 steps |

`pose` showed hand or shape faults in 3 of 3 samples and `portraitset` distorted the face or hair in 2 of 3. Rooms and jointed people in layers were judged by eye and not counted. `loratrain` was not judged.

## 2D pictures, sprites and UI

- [Generate pictures in stages](workflows/how-a-picture-is-made.md) and inspect each result. Choose your own model and sampling. Check lettering and unexpected signatures. Second passes do not sharpen out-of-focus backgrounds. Check proportions, hue and the pixel grid after extending flat artwork. For thin scratches see [repair methods](kinds/repair.md#name-the-method), including the unweighted processor route where supported. Check leftover strokes after removing text.
- Check transparent sprites on a dark background for pale rims. Painted lighting can remain in `litsprite`. When [`pixelize`](kinds/pixelize.md) misses the grid of enlarged pixel art, set `size` in cells. Use `vectorise` for flat shapes or pixel art. [Sprite and image workflows](workflows/images.md)
- Check `phototile` for unaligned boards or brick lines; `shadowproxy` for implausible shadows; `depth` for weak inner relief; `relight` for weak lighting; and `pose`, `detail`, `portraitset` or `refset` for hand, shape, face and hair errors. Check [`turn3d`](TURN3D.md) for revealed paint and stretched surfaces before increasing rotation.

### Edits and layers

- Instruction edits can miss the request, tint other regions or corrupt lettering. Removals can leave foam, mist, glow or a tint. Review numbered uncertain openings in cutouts. Named cutouts can miss fine dark parts, hair gaps or part of an object.
- Touching subjects can be difficult to separate with Klein. Read [the FLUX.3 choice and terms](MODELS.md#swaps), check system memory (about 22 GB) and repeat comparable seeds on the same device. Preserve sources and accepted takes.
- [Split scenes and people into layers](LAYERS.md). Inspect hidden paint, nested parts and narrow outlines. Nets, lace, dense lattices, strings, see-through surfaces, crossed arms, animal and robot joints and doubled-size fills over busy backgrounds are unreliable. Check turning shoulders for scraps and creases. Use `cutout` if edge cleanup alone leaves background in holes. Check lattice motion, garment fringes and openings, and scraps behind moving parts in browser exports.

## Sound

Use the [sound workflow](workflows/audio.md) for effects, ambience, speech, music, repair and mixes. `soundpick` can confuse rain and crackling. Lyric checks can mishear words or flag fractions. Listen for slowed fast tempos, merged styles or SoundFont tails. Use dry speech for `voicefill`. Check effect timing in `videofoley` and listen for wanted tones removed by hum filters in `audiorepair`.

## Video

Use the [video workflow](workflows/motion-video.md). Check motion, edges, block artifacts and brightness drift, particularly when reducing the guided-video canvas. Removal can leave joins, soft patches and ghost shadows. Check mouth synchronization carefully for small or profile mouths and full beards.

## 3D

Use the [three-dimensional model and scene workflow](workflows/3d.md). A reconstruction can lose colours, merge thin features and guess unseen backs. Retexturing can invent detail. Check limbs, hair, collars, foot slide and jitter after rigging or retargeting. Read any `arms: "clip"` warning and inspect the affected motion. `./art config --set three_d=false` hides these workflows.

## Requirements and terms

Use [setup](SETUP.md), `./art doctor --job JOB` and `./art install --dry-run --job JOB` for platform support, fit and download sizes. The pinned PyTorch build for CUDA 13.0 needs NVIDIA driver 580 or newer. Check [model terms](MODELS.md#downloads-and-licences). Anima (`engine=anime`) requires non-commercial, non-production use.
