---
audience: dev
covers: [tools/dev/testrun.py, tools/dev/art_dev.py, eval/artpipe/held_tests.txt]
verified: 33f852f9c
---
# Test runner options
Read when: choosing a test selection or reading its result.

Use `tools/dev/art-dev test --help` from the worktree root. The [test process](process/TESTING.md) explains what to mock and which invariants to check.

- `--changed` selects affected tests. An explicit ref changes the comparison base. Read `selection` in the report for the mapping.
- `--three-d-off` runs with 3D hidden. The test list in `eval/artpipe/held_tests.txt` names cases that require 3D. See [Capability groups and the 3D switch](HELD-3D.md).
- `--details` includes module and case timing. `--report` reads recent history. Compare runs with comparable scope and load.
- `--coverage` requires the optional coverage package from `tools/dev/devtools.txt`. `--disk` disables the memory-backed test scratch option.

The default full run budget is 300 seconds. Read reported skips before treating a passing run as evidence for optional tools.
