---
audience: dev
covers: [tools/dev/testrun.py, tools/dev/mutate*.py, eval/artpipe/test_*.py]
verified: 4f35f1ff4
---
# Testing
Read when: writing or changing a test.

## Write the check

Measure the final output against a known answer or check an invariant. Prove that a known-bad input fails and a valid input passes. Use temporary inputs and mock model calls. The offline runner guards shared runtime directories and blocks connections to the managed ComfyUI port.

The runner discovers `eval/**/test_*.py` and `tools/artpipe/capabilities/**/test_*.py`. Use an existing optional-tool gate where appropriate. The test summary records skips.

## Run tests

From the worktree root use `tools/dev/art-dev test` for the full offline suite and `tools/dev/art-dev test --changed` for affected modules. Supply a ref after `--changed` to compare against that ref's merge base instead of main. The default time budget is 300 seconds. Use [Test runner options](../TESTING.md) for selection and reports.

For a single module or test case use the unittest command in the [developer guide](../README.md#environment). Run render benches separately. See [Bench](BENCH.md).

## Mutation score

`tools/dev/art-dev mutate --help` lists the mutation modes. `plan` selects module mutations and relevant tests. `batch` runs the plan and saves completed module results. `report` reads those results. Use an ignored output directory. A module needs a passing clean run before a mutant can be scored.

## Agent benchmark

See [Artpipe agent benchmark](../AGENTEVAL.md) for driver and task options.
Keep `--traces` private. <!-- policy -->
