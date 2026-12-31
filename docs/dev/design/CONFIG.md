---
audience: dev
covers: [tools/artpipe/art_config.py, tools/artpipe/user_extensions.py, tools/artpipe/model_records.py, tools/artpipe/main.py]
verified: 5cb620e86
---
# Configuration and extensions
Read when: changing settings, endpoints or local extension contracts.

Status: implemented. Use `./art config --offline --full` to see effective settings and origins without contacting ComfyUI or endpoints. Use `./art config --json-schema` to see the file contract.

`art_config.load` combines built-in, install, project and environment values. A project can supply overrides under the configured extensions directory. Endpoint and role configuration is in the [setup guide](../../artpipe/SETUP.md#configure). Keep keys in a referenced file or environment variable. A step that requires an unavailable provider can return `needs_config` with the relevant setting.

`user_extensions.py` validates registered graphs, adapters and checks. The [extension guide](../../artpipe/EXTENSIONS.md) describes their contracts. `model_records.py` reads pinned model and component records and maintains the generated indexes. `./art check` reports index drift.

## Configuration boundaries

A canary is a small verification job that checks a ComfyUI installation before acceptance.

| Protection | Rule |
|---|---|
| Safety limits: `.safetensors` only, no unpickling, a new folder per download, `python -I`, project containment, keys never printed | technical safety; a setting would only weaken them | <!-- policy -->
| ComfyUI core and custom nodes outside `./art comfy` | managed with snapshot, canary and rollback | <!-- policy -->
