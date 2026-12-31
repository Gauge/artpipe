---
audience: caller
covers: [tools/artpipe/registry.py, tools/artpipe/artifacts.py, tools/artpipe/acceptance.py]
verified: 4f35f1ff4
---
# How Artpipe runs and keeps results
Read when: a run, a check or a reused result behaves in a way you did not expect

Use the CLI to discover built-in kinds, capability manifests and composite goals. A brief expands into ordered steps with pinned seeds and [typed references](CHAINING.md).
Planning and discovery use the Python standard library, work offline and never load a renderer.

## Execution and acceptance

The runner creates a fresh folder for each step and checkpoints inputs and outputs. ComfyUI jobs record the graph and prompt ID. Blender jobs record their process log. Python capabilities load runtime dependencies when needed.
Never clear another job. <!-- policy -->

A step succeeds only if execution, output integrity and every active acceptance check succeed.
Structural checks `nonempty, decode, finite` run by default. Per-step `integrity` can disable these or
enable `visible` and `audible`. The legacy `max_clipped_samples, max_open_edges, max_nonmanifold_edges` limits
default to null. A count enables each check, including zero. Legacy edge checks apply to solids.
See [media health](HEALTH.md) for per-primary measurements and opt-in limits across all six media groups.
An optional measurement activates when its threshold is supplied, including zero. A disabled gate does not
waive a renderer's own file requirements or the schema of a declared companion.
For example, a step may return `{"name":"coverage","op":">=","threshold":0.2,"actual":0.15,"ok":false}`.
Store ordered `checks` on the step. Missing, invalid, non-finite or errored measurements fail an active check.
Warnings remain review notes. A failing check marks the step and run failed, preserves diagnostics, blocks dependents,
cache publication and delivery of that step, and returns `ok:false` with nonzero exit. Verified successful steps
remain available for bundling. Recovery schedules only unfinished steps.
See [error codes](ERRORS.md) for the returned failure.

## Shared storage and reuse

Use `paths.runtime_home` (explicit `ARTPIPE_HOME`, Git common checkout or standalone root). Reserve these relative paths.

| Runtime path | Contents |
| --- | --- |
| `output/artpipe/<UTC-random>/` | Exclusive run directory, atomically replaced `manifest.json`, error log and one directory per step |
| `output/review/<run>-<nonce>/` | Verified copies with relative layout and a pending review record, staged then renamed |
| `data/artpipe/cache/steps/<sha256>/` | Immutable step snapshot with inventory, primary path, source run and payload |
| `data/artpipe/` | Existing render lock, shared library caches (including Blender and voice) and GPU broker database |

Code, recipes and ordinary inputs stay checkout-relative. Saved plans and the launcher cache use the runtime home.
Run lookups accept older checkout-local runs. An ambiguous ID requires the manifest path.
Never migrate or overwrite accepted takes. <!-- policy -->
Verify local source digests before reusing them across checkouts.
Record run ID, state, expanded job, tool and lock hashes, resolved models and per-step inputs, outputs, hashes,
graphs, elapsed time, checks, cache decision and origin. Checkpoint before work, on submission and after each step.

Start with explicit `run --cache` for eligible plugins. Default runs render fresh. Legacy steps bypass reuse.
Cache entries include the steps’ options, input content and dependencies. A hit copies verified files into the new run and runs its output checks. Review decisions belong to each run.

## Model registry

`model_registry.resolve(id) -> {id,family,components,vram_mib,...}` reads a profile, lock group or component.
Each component has `id,source,path,sha256,bytes,license,commercial_use,commercial_outputs,parents`.
Join the file locks to reviewed terms by digest. Follow parents once and reject unknown links and cycles.
Commercial weight use and output rights are distinct. Unreviewed rights stay unknown. VRAM can be null.
Planning needs only metadata. The runner verifies pinned bytes and SHA-256 before use, including cache hits.
Each step records direct component IDs in `selections`. Step and run `provenance.models` include transitive
dependencies and upstream assets, and the 2.5D companion preserves the same step snapshot.
Regenerate the public table with `./art models --write-licenses`. `./art check` detects drift.
The installer and doctor use the same step dependencies as the runner. A plugin's optional `install_options()`
hook returns step overrides for additional choices. Only explicitly selected components are downloaded.
See [on-demand installation](COMPATIBILITY.md#installing-only-the-selected-weights) for flags and size semantics.

## More

- [The 2.5D record](RECORDS.md#shared-25d-record)
- [The GPU queue](QUEUE.md)
- [Your own ComfyUI graphs](COMFY.md#supplied-graphs)
