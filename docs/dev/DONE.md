---
audience: dev
covers: [tools/dev/, eval/artpipe/]
verified: 33f852f9c
---
# Definition of Done
Read when: judging whether a branch or a block is finished

A worktree branch is ready for validation and merge when every item below holds.

## Git and Scope

- Work on a dedicated worktree branch created from `main`.
- Commit only your own reviewed files; do not merge into `main`. Never commit models, outputs or secrets, add a remote or push. <!-- policy -->

## Checks and Tests

- `./art check` passes with `ok: true`.
- Run tests for all changed modules with `tools/dev/art-dev test --changed`, or one module with `cd eval/artpipe && "$PY" -m unittest test_<module>` (`PY` as in [docs/dev/README.md](README.md#environment)).
- Run the full test suite before merging.
- Keep new unit tests within the 5-minute full-suite budget: use small fixtures and never run real ComfyUI renders inside unit tests. <!-- policy -->
- Check invariants across several tiny generated examples. Vary sizes, alpha modes, topology and other applicable properties. Reserve exact fixture values for a specified contract.

## Real-Render Evidence

> Breadth first: a workflow is done when it works end to end on a small varied sample and its weaknesses are recorded; serious tuning waits for the full picture.

- A block needs a look at a subject it has never seen before it counts as finished: see [Building blocks](process/WORKFLOW.md#building-blocks).
- Run each changed workflow end to end on a [varied corpus sample](CORPUS.md) with pinned seeds. Use about 3–5 cases per branch and reserve the full set for nightly validation. Vary subjects, styles, scales and failure modes. Use different models or backends where applicable.
- Fix broken behavior. Record remaining weaknesses and tuning ideas as follow-ups, then move on to the next workflow.
- Use the shared ComfyUI (`127.0.0.1:8188`) or Blender while holding `render.lock` for renders. Exercise local CPU checks directly.
- Record the selection command, case IDs, model and seed per take, pass count and denominator, measurement errors and worst cases with paths. Separate deliberate defects from ordinary inputs and explain unexpected passes and failures.
- Justify each threshold with a distribution across the sample, units, applicable sample size, percentiles, worst examples and false positives or misses. Keep subjective limits opt-in when evidence is inconclusive.
- For defect fixes, include before-and-after render outputs.
- Review outputs at target resolution and playback speed; record reviewer (agent or human), seeds, and output paths. <!-- policy -->

## Contracts, Licenses, and Docs

- Failing acceptance checks return `ok=false`, not only a warning.
- Log source and license facts for every new model or tool in `docs/artpipe/LICENSES.md` (and the model registry once available). <!-- policy -->
- Check the exposed options with `./art describe <kind>` and update affected guides.

## Validation

- Validate the branch independently before merge.
