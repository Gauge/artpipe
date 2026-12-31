---
audience: dev
covers: [eval/artpipe/acceptance/measure.py, eval/artpipe/acceptance/chains_trial.py]
verified: 33f852f9c
---
# Scoring a caller trial
Read when: grading a completed acceptance session.

Start with the exact user request and delivered files. Have a separate reviewer judge the result before consulting the caller transcript. Compare at delivery resolution and playback speed where applicable. Give a reason for any failing item.

## Smoke subset

Choose a small subset of the [checked-in stories](../../eval/artpipe/acceptance/stories/) that exercises the changed behavior. For planning changes, use the same brief and configuration across revisions and compare the plan and doctor response before considering a live run.

## Evidence

- Check requested dimensions and format, usable transparency or alignment where required, and whether the requested edit preserved the surrounding content.
- Use [measure.py](../../eval/artpipe/acceptance/measure.py) for size, alpha, colour-variant and palette measurements. These are diagnostic evidence. The reviewer still judges whether the delivered asset meets the request.
- Record the commit, story, model, output paths, measured facts and reviewer verdict. Use `driver.json` and the command log for token, timing and recovery evidence. Keep private inputs and transcripts in the runtime home.
