---
audience: dev
covers: [tools/dev/testrun.py, tools/dev/dev_main.py, tools/dev/test-costs.json]
verified: ec356587d
---
# Run the full offline suite

Read when: running the full test suite from a checkout.

From a development checkout:

```sh
tools/dev/art-dev test --full
```

On Windows, run `python tools/dev/art_dev.py test --full` with the project interpreter.

The runner checks recipes and schedules whole test modules from the longest measured duration to the shortest. It updates estimates with local runs and checks available host memory before dispatch. Large modules use single-use workers so their memory is released on completion. Blender modules can overlap within their own slot limit. Each worker has a disposable runtime and scratch directory. The summary prints failures first, then one line with the counts and elapsed time.

The full run copies the installed Manifold, OpenColorIO and workbench compiler libraries for the offline solid and colour cases. Case resets restore the native fixtures. Workers share the private compiler copy. Missing optional dependencies retain the skip reasons supplied by their tests.

Use `--workers N` to cap workers and `--keep-free-mib N` to reserve host RAM. An explicit `--budget SECONDS` sets a suite deadline. Each submitted module has 30 minutes to return, and a full run waits up to five minutes for enough available RAM when no worker can start. The runner checks that each selected file returns exactly one result and names files that are missing, duplicated or unfinished. The developer command without `--full` returns JSON. `--report` shows recent runs, and `--details` adds per-case timings to the JSON.
