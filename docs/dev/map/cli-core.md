---
audience: dev
covers: [art.py, tools/artpipe/main.py, tools/artpipe/art_config.py, tools/artpipe/areas.py, tools/artpipe/held.py, tools/artpipe/paths.py, tools/artpipe/installation.py, tools/artpipe/setup_runtime.py, tools/artpipe/setup_settings.py, tools/artpipe/setup_tools.py, tools/artpipe/setup_windows.py, tools/artpipe/contract.py, tools/artpipe/block_jobs.py, tools/artpipe/registry.py, tools/artpipe/handoffs.py, tools/artpipe/health.py, tools/artpipe/host_info.py, tools/artpipe/capacity.py, tools/artpipe/readiness.py, tools/artpipe/residency.py, tools/artpipe/probe.py, tools/artpipe/fit_rule.py, tools/artpipe/capabilities/, tools/artpipe/block_needs.py, tools/artpipe/caller_files.py, tools/artpipe/chain_recipes.py, tools/artpipe/no_servers.py, tools/artpipe/route_fields.py, tools/artpipe/source_recipe.py, tools/artpipe/user_extensions.py, tools/artpipe/ways.py]
verified: 4f35f1ff4
---
# CLI core: entry, config, paths, setup and health
Read when: changing CLI parsing, capability discovery, configuration, routes or installation.

- `art.py` enters `main.py`. Start with its parser and then follow the selected command. `contract.py` defines built-in step fields and validation. `steer.py` expands briefs into steps.
- `registry.py` discovers capability manifests and loads their hooks. Look in `tools/artpipe/capabilities/KIND/` for a plugin’s `manifest.json`, runtime adapter and optional planning hook. See [Adding a block](../process/NEW-BLOCK.md).
- `block_jobs.py` groups routes by caller intent. `ways.py` builds model and method choices. `areas.py` groups kinds, goals and chains. `held.py` uses those groups to hide 3D when configured.
- `paths.py` selects the runtime home. `art_config.py` resolves settings. `setup_settings.py`, `setup_tools.py` and `setup_runtime.py` handle setup questions and pinned dependencies. Use `./art config` to inspect the resolved settings.
- `capacity.py`, `host_info.py`, `readiness.py` and `fit_rule.py` contribute device and fit facts. See [runs](runs.md) for their use during admission.
