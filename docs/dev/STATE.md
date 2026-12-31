---
audience: dev
covers: [tools/artpipe/main.py, tools/artpipe/held.py, tools/artpipe/areas.py, tools/artpipe/block_jobs.py, workflows/artpipe/models/terms.json]
verified: 4f35f1ff4
---
# Artpipe 1.0 scope
Read when: checking which work belongs in the release.

Artpipe plans, runs and reviews local jobs for game assets. The 1.0 focus is 2D pictures, sprites and staged editing. Use `./art route` for the available work, `./art describe KIND` for its fields, and `./art config` for local requirements. The [release guide](../artpipe/RELEASE-1.0.md) describes the caller workflow. See [known issues](KNOWN-ISSUES.md) for limits and the [3D feature gate](HELD-3D.md) for hidden features.

- [DECISIONS.md](../artpipe/DECISIONS.md): Keep outputs engine-agnostic. Generic, engine-neutral exports stay; Godot, Unity, Unreal and Tiled emitters, scripts and shaders are out of scope. Exclude in-engine tests from the default suite. <!-- policy -->
- Anima (`engine=anime`) requires non-commercial, non-production use. <!-- policy -->
