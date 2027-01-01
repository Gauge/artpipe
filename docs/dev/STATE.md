---
audience: dev
covers: [tools/artpipe/main.py, tools/artpipe/held.py, tools/artpipe/areas.py, tools/artpipe/block_jobs.py, workflows/artpipe/models/terms.json]
verified: 389757eb7
---
# Current scope
Read when: checking which work belongs in the release.

Artpipe plans, runs and reviews local AI art workflows for any project. Use `./art route --full` for the workflow catalogue, `./art describe KIND` for its fields, and `./art config` for local requirements. The [caller guide](../artpipe/README.md) describes how to run a job. See [known issues](KNOWN-ISSUES.md) for limits and the [optional 3D switch](HELD-3D.md) for installs that hide 3D.

- [DECISIONS.md](../artpipe/DECISIONS.md): Keep outputs engine-agnostic. Generic, engine-neutral exports stay; Godot, Unity, Unreal and Tiled emitters, scripts and shaders are out of scope. Exclude in-engine tests from the default suite. <!-- policy -->
- Anima (`engine=anime`) requires non-commercial, non-production use. <!-- policy -->
