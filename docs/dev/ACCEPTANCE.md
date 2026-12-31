---
audience: dev
covers: [eval/artpipe/acceptance/, eval/artpipe/test_chain_recipes.py, AGENTS.md]
verified: 33f852f9c
---
# Caller acceptance suite
Read when: preparing a caller trial or adding a user story.

Use the [acceptance tools](../../eval/artpipe/acceptance/README.md) to run end-to-end [user stories](../../eval/artpipe/acceptance/stories/) or one-line workflow trials (`eval/artpipe/acceptance/chains_trial.py`) with a fresh caller checkout. The harness records the prompt, commands, timing and outputs.

## Preparing a session

1. Pin a clean trial checkout to the revision under test and select a separate scratch root and caller model endpoint.
2. Run `python eval/artpipe/acceptance/chains_trial.py --help` to prepare a trial project, verify required workflow fixtures and launch a configured caller.
3. Preserve the reported outputs and [score the results](ACCEPTANCE-SCORING.md). Keep transcripts and private fixtures in the runtime home.

The checked-in story files define the requests. Keep the same request and input files when comparing two revisions. Use additional scenarios only when the change needs coverage beyond those files.
