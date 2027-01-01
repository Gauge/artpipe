---
audience: caller
covers: [tools/artpipe/chain_recipes.py, workflows/artpipe/chains/]
verified: 7752c897f
---
# Complete workflow recipes
Read when: planning a job across media or capability boundaries

`./art route --full` lists the recipes under `workflows`. `./art route GOAL` gives a recipe path and its overridable step IDs. Ensure any `missing_kinds` are available. Put ordinary fields under `overrides.STEP` and check them with `./art describe KIND --full`. For larger changes edit a copy of the recipe’s `steps`. Bind file slots with `--inputs`.

```sh
./art plan '{"goal":"chain_picture","seed":49,"overrides":{"picture":{"engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","prompt":"A copper weather vane"}}}' --save weather-vane --brief
./art doctor --job weather-vane
```

For a picture that needs staged review, [generate and inspect the draft](how-a-picture-is-made.md) before enlargement. Use [named outputs and recovery](../CHAINING.md) and review the results at target size or playback speed.

- **Pictures into motion.** In `chain_moving_picture`, use the relit still as the locked opening and appearance reference. Make the `bed` sound as long as the film. `ambience` takes the length of the film unless you set its `seconds`. Check later frames for blocks and texture drift.
- **Video removal.** In `chain_video`, name subjects, attachments, shadows and reflections separately in `overrides.track.parts`. Select tracks to remove with `overrides.fill.parts` and describe only the background in `overrides.fill.prompt`. For a mask, use `overrides.fill.mask_input` and include the whole shadow. A wide rectangle that exceeds three quarters of a frame falls back to an outline. An unresolved dark patch can stop the job. To add a different object, use `overrides.replace.prompt`. If removing several subjects, choose the replacement's location with `overrides.replace.part` or `overrides.replace.mask_input`. See [the video workflow](motion-video.md).
- **Characters.** For `chain_2d_character`, preserve the mid-stride side view with separated limbs. Play idle and walk before delivery. For `chain_3d_character`, intake supplied identity references first. [Character workflow](references-characters.md)
- **Sound.** For `chain_game_pack` choose `airnoise: "wind"` or `"room"` for a processor-generated loop. Omit `bed` and `loop1` through `loop4` overrides and `ambience.prompt`. About half of the generated `bed` takes hum, crackle or hold voices, so the recipe makes four and picks one. If none is good it uses MOSS, which needs `./art install sfx_moss`. If the generated takes and fallback fail, use `./art recover RUN --again bed --seed N --save retry1`. In `chain_music`, cross-reference the two `audiopack` masters and verify bar switches with the recipe’s `tense_review` step. See [audio workflows](audio.md).
- **Repair.** Use `./art route chain_repair` for the required picture, mask and recording slots. Cover the whole mark with the mask and compare the patch at full size. For repaired recordings check the mains frequency and skipped notches in `audiorepair.json`.

`./art status RUN --outputs` gives deliverables. For talking-character, adaptive-music and three-dimensional scene details, read the selected recipe and its kinds before planning.
