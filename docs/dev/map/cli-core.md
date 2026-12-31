---
audience: dev
covers: [art.py, tools/artpipe/main.py, tools/artpipe/art_config.py, tools/artpipe/areas.py, tools/artpipe/held.py, tools/artpipe/paths.py, tools/artpipe/installation.py, tools/artpipe/setup_guided.py, tools/artpipe/setup_runtime.py, tools/artpipe/setup_settings.py, tools/artpipe/setup_tools.py, tools/artpipe/setup_windows.py, tools/artpipe/contract.py, tools/artpipe/block_jobs.py, tools/artpipe/registry.py, tools/artpipe/doc_rules.py, tools/artpipe/handoffs.py, tools/artpipe/health.py, tools/artpipe/host_info.py, tools/artpipe/capacity.py, tools/artpipe/readiness.py, tools/artpipe/residency.py, tools/artpipe/probe.py, tools/artpipe/fit_rule.py, tools/artpipe/capabilities/, tools/artpipe/block_needs.py, tools/artpipe/caller_files.py, tools/artpipe/chain_recipes.py, tools/artpipe/no_servers.py, tools/artpipe/route_fields.py, tools/artpipe/source_recipe.py, tools/artpipe/user_extensions.py, tools/artpipe/ways.py, eval/artpipe/test_caller_guidance.py]
verified: 5cb620e86
---
# CLI core: entry, config, paths, setup and health
Read when: changing CLI parsing, capability discovery, configuration, routes, doctor replies or installation.

- `art.py` enters `main.py`. `contract.py` defines built-in step fields and validation; `steer.py` expands briefs into steps.
- `registry.py` discovers capability manifests under `tools/artpipe/capabilities/KIND/` and loads their hooks; `doc_rules.py` tracks full capability rules ([Adding a block](../process/NEW-BLOCK.md)).
- `block_jobs.py` groups routes by caller intent; `ways.py` and `route_fields.py` build routes and alternatives; `areas.py` and `held.py` classify and gate 3D. Keep `./art describe KIND` compact (`--full` expands bounds and help), keep measured values distinct from estimates (`job_fit.py`, `job_timing.py`), never switch alternatives without caller instruction, and return the nearest route when a goal is unsupported. Verify caller decision paths with [caller acceptance](../ACCEPTANCE.md).
- `paths.py` resolves the runtime home; `art_config.py` loads settings (`./art config`); `setup_guided.py`, `setup_settings.py`, `setup_tools.py` and `setup_runtime.py` manage setup and pinned dependencies.
- `capacity.py`, `host_info.py`, `readiness.py` and `fit_rule.py` provide host and fit verdicts for `./art host` and `./art doctor --job JOB` ([runs](runs.md)).
