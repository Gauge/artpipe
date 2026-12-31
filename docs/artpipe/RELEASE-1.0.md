---
audience: caller
covers: [tools/artpipe/main.py, tools/artpipe/chain_recipes.py, tools/artpipe/registry.py, tools/artpipe/steer.py, tools/artpipe/broker.py, tools/artpipe/layerset.py, tools/artpipe/layer_steps.py, tools/artpipe/litsprite.py, tools/artpipe/repaint.py, tools/artpipe/vid2sheet.py, tools/artpipe/areas.py, tools/artpipe/held.py, tools/artpipe/capabilities/layerwork/, tools/artpipe/capabilities/layerexport/, tools/artpipe/capabilities/livesplash/, tools/artpipe/capabilities/videofill/]
verified: 33f852f9
---
# Artpipe 1.0 release notes
Read when: checking what Artpipe 1.0 does, its known limits, what it needs and how to start.

Artpipe is a local command-line toolkit (`./art`) that makes game assets on your computer and answers in JSON for a calling AI agent or by hand, alongside three simple screens inside ComfyUI. Models, caches, jobs and outputs stay under the project folder. Setup and install fetch weights as requested.

Counts on this page come from strict checks on fixed test wishes and on 25 random public pictures (3 drawn by lot for whole-scene layering), each judged against the wish's must-haves; the updated removal counts below (`17 of 25` on saved drawings and `4 of 6` on new pictures) were made by the makers themselves.

## 2D pictures, sprites and UI

**Pictures and finishing**
- [Make a picture in stages](workflows/how-a-picture-is-made.md) with a look after each: drafts (`image`, 8 of 10 usable when choosing the way), then `second_pass` (3 of 4; small gain on photos, does not sharpen out-of-focus backgrounds), `enlarge` with new texture (4 of 4), `upscale` without new texture, `finish` (3 of 4), whole-picture `recolour` (3 of 4) and `portrait` (3 of 4). You choose the model and settings from `./art route image`; there is no default. On strict wishes with fixed must-haves, Krea 2 (7 of 8; commercial use under $1M yearly revenue) and Klein (7 of 8) were most consistent, followed by Z-Image (5 of 8). Generated lettering can come out wrong, and painted styles can add signatures.
- Extend past an edge (`outpaint`: 6 of 6 usable; occasional framing or tone shift on real photos). Extending flat or pixel art can soften colours or break the pixel grid.
- Repair a scratch or stain (`repair`: 10 of 12 usable; `method: "mend"` fills thin marks on CPU without weights when plan confirms it; see [methods](kinds/repair.md#name-the-method)).
- Read lettering (`textblock`: 4 of 4 usable; removal can leave fragments or a visible patch).

**Game sprites, UI and sheets**
- Transparent sprites from words (`sprite`: 4 of 4 usable; faint pale rim can show on dark ground), procedural effects (`fx`: 4 of 4; particles and shapes, not painted flames), UI pieces (`uikit`: 4 of 4), game fonts (`fontatlas`: 3 of 4), sprite sheets (`atlaspack`: 3 of 4), sprite light maps (`litsprite`: 3 of 4; painted light stays), tiny icons (`pixelicon`: 1 of 1) and [`vid2sheet`](kinds/vid2sheet.md) to extract a sprite sheet from a clip.

**Simple screens in ComfyUI**
- [Three screens](COMFY-APPS.md) for working directly in ComfyUI: **Generate pictures**, **Cut out** and **Change a picture** (usable picture among four for 10 of 12 wishes in at most two rounds). Small-change phrasing ("a little") is often read as a large change, and layering has no screen yet.

**Planning, recovery and queues**
- `./art plan` and `./art doctor` check inputs, settings, memory and encoders before anything runs; `./art recover` reuses finished steps and trained LoRAs; `--cache` reruns when companion files change.
- With [two NVIDIA cards](SETUP.md#two-nvidia-cards), each card keeps its own queue and waiting jobs report why ([QUEUE.md](QUEUE.md)).

### Editing and layering

- **Add or replace a thing (`edit`, `repaint`)**: 15 of 25 usable on random public pictures (9 of 10 on generated pictures). Models can ignore the wish, alter extra areas, darken or tint the picture, or garble longer lettering.
- **Remove a thing (`edit` remove)**: 17 of 25 usable on saved drawings and 4 of 6 on new pictures in the makers' own count (strict count: 15 of 25 on random public pictures, 10 of 12 on generated). Soft edges such as foam, mist and glow can leave traces, and large removals can tint the picture.
- **Cut something out (`cutout`)**: 10 of 25 usable on random public pictures in the single-subject strict count (8 of 10 on generated), with doubtful openings numbered for review. Cutouts of several named things (`things`) keep far more thin and dark parts, though they still lose whiskers, claw tips and hair gaps; a named subject can also come out half-complete.
- **Take one subject out of a touching group**: Klein is the default model for changing pictures (0 of 24 clean drafts on the six hardest generated group pictures). FLUX.3 is a choice by name under the FLUX Kommunity License (commercial use under $5M yearly revenue; needs about 22 GB of RAM; seed holds only on the same card); it produced 10 of 10 usable drafts on generated group tests and has not been counted on random public pictures.
- **Rooms, things and jointed people in layers ([LAYERS.md](LAYERS.md))**: judged by eye, not yet counted on random public pictures. `layerfind`, `layerwork`, `layerise` and `layerexport` (PSD, ORA, PNG, Spine, DragonBones) split rooms, props and jointed people (`./art character` steps 1 to 3 are 2D), but thin pipes and railings bring background along, creases or scraps can appear at turning shoulders, and crossed arms are not handled.

### Other measured limits

- **Whole scenes taken apart on random public pictures**: 0 of 3 usable, at about 35 to 40 minutes per round over several rounds. Finding and cutting parts works better than painting behind; thin details such as whiskers, letter outlines and stems get lost, and nested subjects can tear apart.
- **Hidden-area fills on busy pictures at double size**: 0 of 6 clean for both Klein and FLUX.3.
- **Repeating texture from a photo (`phototile`)**: 0 of 4 usable — bricks and boards do not line up.
- **Flat shadow under a figure (`shadowproxy`)**: 0 of 4 usable.
- **Cleaning a rough mask edge alone (`layeredge`)**: 0 of 4 usable — keeps background through openings; use `cutout` instead.
- **Unsupported structures and strict community models**: nets, lace, dense lattices, harp strings and see-through objects are not separated; robots and animals split at joints are unreliable; older community models miss fixed must-haves on strict wishes (FaeTastic 0 of 8, WAI 0 of 8, Juggernaut 2 of 8, WildCardX 2 of 8).

### Motion, surfaces and other 2D tools

- Moving parts (`layerfind`, `layerise`, `layerwork`, `partsplit`, `layeredge`, `layerorder`, `layershadow`, `layerfill`, `layerclean`). Doors and simple gates work. Lattice sails fail.
- Lifting clothes piece by piece (`undress`, `wardrobe`: 3 of 10 clean on first try and 10 of 10 for clothes beneath). Fringes, hand holes and buttonhole edges fail.
- Browser splash export (`livesplash`, [guide](workflows/images.md#living-picture-from-words); can leave scraps behind moving parts) and walk and run cycles (2 of 4 usable).
- `detail` (1 of 4; hands barely improve), `pixel` from words (2 of 4; background often needs `cutout`), [`pixelize`](kinds/pixelize.md) (set `pixel_art` by hand on enlarged pixel art).
- `material` (1 of 1), `autotile` (2 of 4), `materialset` (1 of 4), `vectorise` to SVG (1 of 4; flat and pixel art only).
- `depth` (1 of 4; inner relief weak), removing lettering (`textblock`), `relight` (weak by default), flat/pixel `outpaint`, `pose` (3 of 3 samples had hand or shape faults), `portraitset` (2 of 3 distorted face or hair), `refset` (turning step 23 of 100), `turn3d` (clean up to about 20 degrees) and `loratrain` (unjudged).

## Sound

Make effects, ambience loops (`airnoise` on CPU), voices, dialogue with subtitles, [music](kinds/audio.md), stems, mixes, audio repair and `chain_game_pack`.

`soundpick` can mistake rain for crackle ([guide](../../tools/artpipe/capabilities/soundpick/README.md)). Lyric checks mishear sung words and `audioqa` flags written fractions. Mixed styles merge, fast tempos slow and SoundFont tails can ring past the stop. `voicefill` expects dry speech. `videofoley` can miss contacts. `audiorepair` hum notches can cut wanted tones.

## Video

Generate clips from words or stills (`video`, `guidedvideo`). Edit them with `videocut`, `interpolate`, `videoupscale`, `lipsync`, [videofill](../../tools/artpipe/capabilities/videofill/README.md) and film chains (`chain_video`, `chain_moving_picture`, `chain_talking_character`).

Clips can show low motion or hard edges. `guidedvideo` breaks into blocks below 832 × 480 and brightness can drift. Removal can leave joins, soft patches or ghost shadows. `lipsync` struggles on mouths under 16 px, profiles or full beards.

## 3D

Build models (`mesh`, `photoscan`, `splatgen`), modular sets, terrain, machines and scenes. Tools cover textures, splitting, [rigging](kinds/rig.md), motion (`retarget`, `mocap`, `textmotion`, `faceanim`, `clothbake`), directional sprites (`dirsprite`, `impostor`, `voxstack`) and `./art character` steps 4 to 6.

Models can lose colours and guess unseen backs ([repainting](kinds/mesh.md) can invent details). Thin features can merge. `rig` can bind skin to the wrong limb or move hair and collars with arms (`arms: "clip"` on `retarget` warnings). `mocap` and `textmotion` can jitter or slide feet.

Set `./art config --set three_d=false` to hide 3D.

## What machine it needs

- **System**: x86-64 Linux with glibc, or x86-64 Windows, with Git. Guided setup finds Python 3.11.4 or newer or offers to download it. On Windows it installs the picture screens; Blender and the separate worker environments need [manual setup](SETUP-WINDOWS.md). Without Bash, replace `./art` with `python art.py`.
- **CPU vs GPU**: atlases, `fx`, `uikit`, `fontatlas`, `airnoise` and `livesplash` export run on CPU. CUDA workflows need an NVIDIA GPU with driver 580 or newer. Picture generation with `klein` at 1024 px has run on an 8 GiB card with system-memory offload; heavier video, 3D and optional models need more card or system memory.
- **Space, fit and licences**: check downloads with `./art install --dry-run --job JOB`, memory with `./art doctor --job JOB` ([SETUP.md](SETUP.md)), and commercial terms with `./art route GOAL`, `./art models NAME` or `./art licenses`. Anima (`engine=anime`) requires non-commercial, non-production use. Artpipe itself is under the [Apache License 2.0](../../LICENSE).

## How to start

1. Install the picture screens with `./art setup --guided` on Linux or `.\art setup --guided` on [Windows](SETUP-WINDOWS.md). It asks three questions, shows the downloads and prints the link to each screen. An agent runs `./art setup` and answers its questions (or uses `--unattended` when nobody can answer).
2. List goals and inspect a goal's models, ranges and licences:
   ```sh
   ./art route
   ./art route image
   ```
3. Plan a picture with a chosen model and settings, check downloads and fit, start ComfyUI and run:
   ```sh
   ./art plan '{"goal":"image","seed":17,"prompt":"a ceramic lantern on a wooden table","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024]}' --save lantern --brief
   ./art install --dry-run --job lantern
   ./art doctor --job lantern
   ./art comfy start --job lantern
   ./art run lantern
   ```
4. Read outputs with `./art status MANIFEST`, or open a [ComfyUI screen](COMFY-APPS.md) from the links that `./art comfy start` shows under `screens`. For the full caller loop, read [README.md](README.md).
