---
audience: caller
covers: [tools/artpipe/paths.py]
verified: 7752c897f
---
# Sharing an Artpipe runtime
Read when: working in a linked Git worktree

`./art host` or `./art doctor` reports `code_root` and `runtime_home`. Your checkout owns code, workflows and ordinary inputs. Linked worktrees normally use the main checkout’s runtime. A standalone checkout uses its own folder. If discovery reports broken Git pointers, check the runtime before writing.

Set `ARTPIPE_HOME` to override discovery. Relative values start at the code root. Use the same runtime home for every client of a managed ComfyUI server so they share the corresponding render lock and broker. Never stop or restart it while another job uses it.

The runtime holds installed tools, models, saved plans and caches. Run manifests live under `output/artpipe/` and review bundles under `output/review/`. Use the returned manifest path to locate the run. When a run ID matches more than one stored run, use the absolute manifest path. Preserve sources and accepted takes.

Use [status](RUNS.md#status-and-recover) for actual outputs and [bundle](RUNS.md#bundles) for delivery. `./art run JOB --cache` can copy a verified cache result for eligible steps. The manifest’s step `cache` field reports that choice. A staged review copy is separate from the cached result.
