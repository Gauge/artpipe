---
audience: caller
covers: [tools/artpipe/chain_recipes.py, workflows/artpipe/chains/]
verified: 4f35f1ff4
---
# Complete workflow recipes
Read when: planning a job that crosses several media or block boundaries

Plans check the declared file types and named outputs. Review the rendered results for fit and quality.

`./art route` lists the `chain_*` goals under `workflows`. A route lists its recipe, ordered kinds and the step IDs you can customise. `missing_kinds` lists blocks that must be present in the checkout before the job can be planned.

The picture chain generates an illustration, enlarges it and writes a WebP. To control the draft, [make and review it first](picture-review.md), then plan its enlargement and export as separate steps.

```sh
./art plan '{"goal":"chain_picture","seed":49,"overrides":{"picture":{"engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","prompt":"One copper weather vane on a cedar roof, gouache illustration."}}}' --save weather-vane --brief
./art doctor --job weather-vane
./art run weather-vane
```

Each override is keyed by step ID and uses ordinary step fields. Check them with `./art describe KIND`. For a more substantial change, copy the recipe and edit its `steps`, keeping producers before consumers. Bind file inputs using `--inputs`.

Use the [motion and video guide](motion-video.md) to remove an object from an existing clip. Its `videofill` brief starts from your clip and mask and enables background reuse for a fixed shot. `chain_video` starts from a generated clip and also makes a larger, smoother export with sound.

For `chain_video`, name the subject and any loose attachments or reflections separately in `overrides.track.parts`. The default removal selects the ball and shadow. With one renamed subject it selects that subject and shadow. Use `overrides.fill.parts` to choose other subjects or attachments, and check the plan for which tracks will be removed. Describe the surface alone in `overrides.fill.prompt`. If a long attachment makes a box cover too much of the scene, supply aligned PNG masks around the object, attachment and shadow in `overrides.fill.mask_input`. If `fill` leaves an unresolved dark plate, it stops with an error instead of continuing through upscale and export.

To put a different object in the cleaned shot, use `overrides.replace.prompt` for the new subject and its shadow. The addition starts from `@fill/frames.json` and takes its placement from a single selected subject. If the removal selects several subjects, set `overrides.replace.part` to name the placement track or supply a separate mask.

```sh
./art plan '{"goal":"chain_repair"}' --inputs '{"picture":"input/print.png","mask":"input/scratch.png","recording":"input/room.wav"}' --save restore --brief
```

Set `three_d=false` to hide `chain_3d_character` and `chain_3d_scene`.

| Goal | Last hand-off or delivery |
|---|---|
| `chain_picture` | Picture → upscale → [WebP](../../../tools/artpipe/capabilities/webimage/README.md) |
| `chain_moving_picture` | Layers → relight → 49-frame VACE clip from a locked opening and reference → mux ambience |
| `chain_2d_character` | Side-view figure in mid-stride → partsplit masks and joints → idle and walk rigs → atlas with named clips |
| `chain_3d_character` | Written design → first picture → mesh preparation → rig → retargeted GLB and an 832 px film from the front, three quarters and the side |
| `chain_3d_scene` | Retexture → scene placement → HDR sky and 512 px turntable frames |
| `chain_video` | Text-guided track → shadow-inclusive fill → upscale → interpolation → movie with sound |
| `chain_talking_character` | Portrait and voice cues → subtitles and a synced 2D talking preview |
| `chain_music` | Symbolic stems → calm and tense bar-grid mixes mastered with one common pair gain (tense at −16 LUFS, ≤ −1.0 dBTP) and checked at every bar switch |
| `chain_repair` | Masked picture repair and enlargement with a separate repaired 48 kHz recording |
| `chain_game_pack` | Prop sprite, effect, ambience and music, with a listening mix |

Use `./art status RUN --outputs` to identify deliverable IDs. For the game pack, bundle them with `./art bundle RUN sprite effect ambience music mix`. Review the media at target size or playback speed. Use visual review to approve the final picture.

- For a 2D character, one picture serves every motion on the sheet, so generate it for the walk: from the side in mid-stride, with the arms and legs apart and the hands and feet in view. Change the character's words in `picture.prompt` and keep the sentences on view and stride. A figure seen from the front steps in place instead; ask for that only when the brief does. The rig brings the arms down by itself. Read its warning: it names the view it used. The rig stops when a joint shows a hole or the feet do not leave the ground one after the other. Play both clips before delivery.
- For an original 3D character, describe the design in `overrides.picture.prompt`. The recipe generates the mesh input. Intake any supplied identity references before generating. `@preview` shows two walk cycles from each of three sides at 24 frames per second. If the figure wears a skirt or coat, `cloth` in the walk's `mapping.json` says how much of the legs still comes through, how far the hem rises and how much of the inner side shows.
- For a 3D scene, place the models and frame them in the turntable before checking the new material. Set the ground and HDR strength to keep detail in the lightest surfaces. Review all angles for clipping and texture seams.
- For a talking character, describe any portrait with a visible face in `overrides.face.prompt`, or put your own picture in `face` of the `talk` step. The mouth is found by itself, and the step fails when it lies outside the face. Look at `mouths.png`: closed and two open mouths. People need no graphics card for this, animals and creatures do.
- The video recipes sample VACE at 832 × 480 and 49 frames. For a moving still, use the relit image as both the locked opening and the appearance reference. Set the scene, camera movement and sound in the `picture`, `drift` and `bed` prompts respectively; calm scene, soft words in `bed.prompt` (gentle breeze, soft patter or distant rustle rather than strong gusts), with `bed` generated at least as long as the film (`seconds: 6`) and `ambience` kept around `-26 LUFS`. The `movie` step writes the MP4 with sound. Watch later frames for colour blocks and texture changes.
- For video removal, track the object, its whole shadow and reflection as separate parts. Select those tracks with `fill.parts` for a wide shape with margin, and describe only the background in `fill.prompt`. A tight mask that leaves a shadow can make VACE redraw the object. When a wide shape would cover more than three quarters of the picture in any frame, the chain keeps the combined outline and warns. Check the tracks and inspect the textured areas across frames before upscaling.
- For scratch or crease repair, let the mask cover the whole mark and a pixel or two around it. The repair fills a thin mark from its two sides before the model works, and warns when part of the mark lies outside the mask. Compare the finished patch to the source at full size. When repairing the recording, use the mains frequency present in the source and check the skipped notches listed in `audiorepair.json`.
- For adaptive music, choose a bar-by-bar chord progression first (one 1-bar section per chord), assign distinct General MIDI `program` patches to `lead`, `bass` and a chord accompaniment stem for the calm mix, write an urgent rhythmic ostinato on those exact same chords (plus optional `drums: true` percussion) for the tense mix, keep both `adaptive` mixes at the same fixed `stem_gain` (`0.2`), master `calm_master` and `tense_master` with cross-referenced `audiopack` `reference` (`@tense` / `@calm`, `true_peak_dbtp: -1.0`) so one common linear gain preserves their calm-vs-urgent loudness relation without shared-stem level jumps, and set `reference: "@calm_master/master.wav"` on `tense_review` (`wavcheck`) to verify switches at every bar.
- For a game scene pack (`chain_game_pack`), render four long steady `bed` takes (`42 s`, `batch_size: 4`), cut each into an overlapped `24 s` loop (`overlap: true`, `target_lufs: -26`, `highpass_hz: "auto"`), and let [soundpick](../../../tools/artpipe/capabilities/soundpick/README.md) choose `ambience`: about half of all takes hum, crackle or hold voices. Give `soundpick` the words of the `bed`, and name sounds that belong there in `allow` (`water` and `static` for rain). If none is good, it tries MOSS (Apache-2.0, `./art install sfx_moss`); if that fails too, the run stops there, after sprite, effect and music are finished, and `./art recover RUN --again bed --seed N --save retry1` renders new takes. For wind or room tone, use `{"goal":"chain_game_pack","airnoise":"wind","overrides":{"prop":{"engine":"klein","steps":12,"sampler":"euler","scheduler":"normal"}}}` or set `airnoise` to `"room"`. One [airnoise](../../../tools/artpipe/capabilities/airnoise/README.md) step named `ambience` supplies the loop directly. Omit overrides for `bed`, `loop1` through `loop4` and the ambience prompt. Change duration with `overrides.ambience.seconds`. Loops are overlapped so no short pulse repeats, write `score` with named General MIDI `program` numbers mastered gently at `-21 LUFS` in `music` so soft background cues sit clearly below the foreground `effect`, and let `mix_raw` (`mixpreview` without `placements`) layer `@ambience`, `@music/master.wav` (repeating to match the longest loop) and `@effect` together from `0 s`.

See [chaining](../CHAINING.md) for named outputs and recovering unfinished jobs.
