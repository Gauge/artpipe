---
audience: caller
covers: [tools/artpipe/flow.py, tools/artpipe/choice.py, tools/artpipe/own_model.py, tools/artpipe/steer.py, tools/artpipe/model_profiles.py, tools/artpipe/finishing.py]
verified: 48000f9b4
---
# How a picture is made
Read when: making any picture from words, before the first command

Artpipe makes drafts. You decide what to keep and which step to run next. If you cannot see pictures, ask your user or an agent who can to look after each step.

## Settle the brief

Record the purpose, delivery size, style and must-haves. Use the final aspect ratio for the draft. Describe the style in visible terms, such as gouache with visible brush strokes and muted colours. Specify counts, positions and connections. Pick a view that shows the joints and overlaps the brief depends on.

## Choose a model and make drafts

Use `./art route image` to choose the model and settings, and `./art describe image` for fields. There is no default for drawing from words. Compare prompt fit, weight and output rights, and doctor’s fit for this machine. [Model evidence](../PICTURE-EVIDENCE.md) explains what the tests cover. Choose an explicit seed. Use `variants` to vary seeds or use `assets` to vary the words, view or model. See [the image guide](../kinds/image.md) for the brief fields.

Look at each draft whole and at actual pixel size. Verify every must-have. Trace joints, count repeated parts and inspect hands, faces and lettering where they matter. Change one thing between drafts so you can see what helped. If most of the image is wrong, revise the wording, view or model. For one bad area, keep the draft and try a local change.

## Make another pass when it helps

Record each look with `./art saw RUN/STEP 'TEXT'`. `./art next RUN/STEP` lists ways to continue from that result. When the picture has a model and settings on record, later generation steps can inherit them. Check the plan before switching model families, because some settings and adapters cannot carry over.

| Goal | When to try it | What to check |
|---|---|---|
| `second_pass` | The composition works and materials or lines need more detail | Faces and hands can change. The gain on photographs can be small. |
| `detail` | A small area needs new paint | It may leave the flaw in place, especially on hands. |
| [edit](../kinds/edit.md) or [removal](../REMOVALS.md) | Add, replace or remove something | Compare the numbered joins and check the whole target and nearby paint. |
| [repaint](../kinds/repaint.md) | Mend a marked defect or extend a border | Inspect the join. Extending flat or pixel art can soften colours or break the pixel grid. |
| [textblock](../kinds/textblock.md) | Read lettering back | Compare the text with the brief and look for missed letters. |
| `enlarge` | The picture is right and needs a larger file with more texture | Inspect tile joins and fine details. |
| [finish](../../../tools/artpipe/capabilities/finish/README.md) | Adjust colour, sharpness or grain at delivery size | Check for halos and lost shadow detail. |

Lower `denoise` to keep a new generation closer to the source. Compare every changed picture to the accepted source at the same size. Return to the earlier result if the new one loses something that matters. Apply finishing last.

## Deliver

Look at the result at the intended size and in its intended setting. Record what you saw and any remaining defects with `./art saw`. Use `./art status RUN --outputs` for deliverable IDs and `./art bundle RUN ID` to stage the selected output. See [picture review](picture-review.md) for optional checks.
