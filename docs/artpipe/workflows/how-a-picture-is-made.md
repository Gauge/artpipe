---
audience: caller
covers: [tools/artpipe/flow.py, tools/artpipe/choice.py, tools/artpipe/own_model.py, tools/artpipe/steer.py, tools/artpipe/model_profiles.py, tools/artpipe/finishing.py]
verified: 7752c897f
---
# How a picture is made
Read when: generating any picture from words, before the first command

Artpipe generates drafts; you inspect and choose each next step. If you cannot see pictures, stop and ask your user or a sighted agent to look after each step.

## Brief and draft

Set purpose, delivery size, matching draft aspect ratio, visible style qualities, counts, positions, connections and a view showing needed joints and overlaps.

Choose the model and settings explicitly. Run `./art route image` for models and fit, then follow the command on the chosen row for ranges and terms. `./art describe image` gives a starter brief. Pin `seed`. Use `variants` for more seeds or `assets` for varied briefs. See [model evidence](../VISUAL.md#what-the-picture-model-evidence-covers) and [image fields](../kinds/image.md).

Inspect each draft whole and at 100% for must-haves, counts, joints, hands, faces and lettering. Change one thing per pass: revise wording, view or model when most fails, or apply a local pass for one bad area.

## Later stages and delivery

Open the picture named by `./art next RUN/STEP`. Log what you saw with `./art saw RUN/STEP 'TEXT'` and add `--decision` with one value. Use `accept` to stage for review, `continue` to open the stage choices, or `stop` to end the review loop. Use `./art next RUN/STEP --stage STAGE` for one stage’s settings or `--full` for all choices. Later passes inherit recorded model and settings. Check the plan before switching families.

- `second_pass` (finer whole pass; faces/hands can shift and gains on photos can be small) or `detail` (one part; hands can stay flawed)
- [edit](../kinds/edit.md) or [removal](../REMOVALS.md) (compare joins), [repaint](../kinds/repaint.md) (mend or extend; flat/pixel edges can soften)
- [textblock](../kinds/textblock.md) (read lettering back), `enlarge` (tiled; check joins), [finish](../../../tools/artpipe/capabilities/finish/README.md) (apply last; check for halos and lost shadow detail)

Lower `denoise` to stay closer, compare at equal size and keep earlier takes on regression. Inspect at delivery size, log defects with `./art saw`, list IDs via `./art status RUN --outputs`, stage via `./art bundle RUN ID`, and see [picture review](picture-review.md).
