---
audience: dev
covers: [eval/artpipe/acceptance/, eval/artpipe/acceptance/measure.py, eval/artpipe/acceptance/chains_trial.py, eval/artpipe/test_chain_recipes.py, AGENTS.md]
verified: 783f00803
---
# Caller acceptance suite
Read when: preparing, running or scoring a caller acceptance trial or adding a user story.

Use the [acceptance tools](../../eval/artpipe/acceptance/README.md) to run end-to-end [user stories](../../eval/artpipe/acceptance/stories/) or one-line workflow trials (`eval/artpipe/acceptance/chains_trial.py`) against a fresh caller checkout.

## Preparing and running

1. Pin a clean trial checkout to the revision under test and select a separate scratch root and caller model endpoint.
2. Run `python eval/artpipe/acceptance/chains_trial.py --help` to prepare a trial project, verify fixtures and launch a configured caller.
3. For a smoke subset, pick checked-in stories covering the changed behaviour. Keep the same request, brief, config and inputs across revisions; compare `plan` and `doctor` responses before live runs.

## Scoring and evidence

Have a separate reviewer inspect delivered files at target resolution and playback speed against the exact user request before reading the caller transcript, giving a reason for any failure.

- Verify dimensions, format, transparency/alignment and preservation of surrounding content.
- Run [measure.py](../../eval/artpipe/acceptance/measure.py) for size, alpha, colour-variant and palette diagnostics (evidence only; the reviewer still decides whether the request is met).
- Record commit, story, model, output paths, measured facts and verdict; read `driver.json` and the command log for token, timing and recovery evidence. Keep private fixtures and transcripts in the runtime home.
