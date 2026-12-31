---
audience: dev
covers: [tools/dev/, eval/artpipe/]
verified: 389757eb7
---
# Definition of Done
Read when: judging whether a branch or block is finished

A worktree branch is ready for validation and merge when every item below holds.

## Git and Scope

- Work on a dedicated worktree branch created from `main`.
- Commit only your own reviewed files; do not merge into `main`. Never commit models, outputs or secrets, add a remote or push. <!-- policy -->

## Checks and Tests

- `./art check` passes (`ok: true`).
- Run `tools/dev/art-dev test --changed` for changed modules, or `cd eval/artpipe && "$PY" -m unittest test_<module>` (`PY` per [developer guide](README.md#environment)) for one module. Run the full test suite before merge.
- Keep new unit tests within the 5-minute full-suite budget: use small fixtures and never run real ComfyUI renders inside unit tests. <!-- policy -->
- Test invariants across several tiny generated fixtures varying sizes, alpha modes and topology; reserve exact fixture values for explicit contracts.

## Real-Render Evidence

- A block requires inspection on a subject it has never seen ([Building blocks](process/WORKFLOW.md#building-blocks)).
- Run each changed workflow end to end on 3–5 [varied corpus samples](CORPUS.md) with pinned seeds across varied subjects, styles, scales, failure modes and backends (reserve the full corpus for nightly validation). Fix broken behaviour and record remaining weaknesses as follow-ups.
- Hold `render.lock` when using shared ComfyUI (`127.0.0.1:8188`) or Blender; run local CPU checks directly.
- Record the selection command, case IDs, model, seed, pass/total counts, measurement errors and worst cases with paths, separating deliberate defects from ordinary inputs. Justify thresholds with sample distributions, units, percentiles, worst cases and false positive/miss rates (keep inconclusive subjective limits opt-in). Include before-and-after renders for defect fixes.
- Review outputs at target resolution and playback speed; record reviewer (agent or human), seeds, and output paths. <!-- policy -->

## Contracts, Licenses, and Docs

- Failing acceptance checks return `ok=false`, not only a warning.
- Log source and license facts for every new model or tool in `docs/artpipe/LICENSES.md` (and the model registry once available). <!-- policy -->
- Verify exposed options via `./art describe <kind>`, update affected docs and validate the branch independently before merge.
