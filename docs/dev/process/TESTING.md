---
audience: dev
covers: [tools/dev/testrun.py, tools/dev/art_dev.py, tools/dev/mutate*.py, eval/artpipe/test_*.py, eval/artpipe/held_tests.txt]
verified: 389757eb7
---
# Testing
Read when: writing, selecting or running a test.

## Write the check

Measure final outputs against a known answer or invariant, proving a known-bad input fails and a valid input passes. Use temporary fixtures and mock model calls; the offline runner guards shared runtime directories and blocks connections to the managed ComfyUI port.

The runner discovers `eval/**/test_*.py` and `tools/artpipe/capabilities/**/test_*.py`. Gate optional tools with existing skip helpers and inspect reported skips before treating a pass as coverage for optional tools.

## Run tests

Run `tools/dev/art-dev test` (default 300-second budget; `--help` lists all options) from the worktree root:

- `--changed [REF]` selects affected tests against `REF` (default `main`); inspect `selection` in the report.
- `--three-d-off` runs with `ARTPIPE_THREE_D=0`; tests listed in `eval/artpipe/held_tests.txt` require 3D ([3D switch](../HELD-3D.md)).
- `--details` adds per-case timings and file counts; `--report` reads recent history.
- `--coverage` requires the optional coverage package in `tools/dev/devtools.txt`. `--disk` disables private tmpfs test scratch.

For one module or test case, use the `"$PY"` unittest command in the [developer guide](../README.md#environment). Run render benches separately ([Bench](BENCH.md)).
For the DirectX normal map’s green-channel sign, run `"$PY" -m unittest test_normalmap.NormalmapMathTests.test_bump_orientation_opengl_vs_directx` from `eval/artpipe`.

Set `ARTPIPE_TEST_CROSSING_PYTHON` to the optional [separate crossing-repair interpreter](../../artpipe/PRINT-PREP.md#early-geometry-check) to run the GPL repair test. Use `ARTPIPE_WINDOWS_WORKBENCH_SMOKE=1` for the native Windows workbench smoke test.

## Mutation score

Use `tools/dev/art-dev mutate --help` (`plan`, `batch`, `report`) with an ignored output directory; a module needs a passing clean run before scoring mutants.

## Agent benchmark

See [Artpipe agent benchmark](../AGENTEVAL.md) for driver and task options.
Keep `--traces` private. <!-- policy -->
