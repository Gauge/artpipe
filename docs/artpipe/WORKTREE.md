---
audience: caller
covers: [tools/artpipe/paths.py]
verified: 4f35f1ff4
---
# Sharing an Artpipe runtime
Read when: working in a linked worktree

Run `./art host` or `./art doctor` to see `code_root` and `runtime_home`.
The checkout containing `art.py` is always the code root.
Linked Git worktrees use the main checkout as their runtime home.
Standalone copies use their own root. Broken Git pointers produce a warning and the same fallback.

Set `ARTPIPE_HOME` to override discovery. Relative paths start at the code root.

```sh
ARTPIPE_HOME=/path/to/runtime ./art doctor
./art models sdxl --local
```

Keep ComfyUI, models, packages and virtual environments in the runtime checkout.
Use the same runtime home for all clients of the server at `127.0.0.1:8188`
so they share `data/artpipe/render.lock`. ComfyUI manages its own input and output files.
Each checkout keeps its workflows, profiles and ordinary inputs. Saved plans use the runtime home.
Artpipe writes runs to `output/artpipe/<id>` and review bundles to `output/review` under the runtime home.
Use the returned relative manifest path or the run ID in any linked checkout. Older checkout-local outputs
remain readable there. Duplicate IDs in both stores are ambiguous and must be addressed by absolute path.

Start review with `./art status MANIFEST` for primary paths, checks, warnings and bundle IDs.
See [status options](RUNS.md#status-and-recover) for the summary budget and full manifest.
`route` shows example `bundle` IDs and filenames. A glob such as `atlas*.png` covers dynamic files.
Use the actual IDs from `plan` or `status` with
`./art bundle MANIFEST ID…`. Reports and editing sources stay in the run. Staging verifies files
and retains all warnings even when the status summary was shortened.

Shared caches live under `data/artpipe`. Runs render fresh unless given `./art run JOB --cache`.
Eligible steps verify pinned models and copy verified cache hits. Inspect each manifest step's `cache`
field for the decision. Changing a staged file never changes the cache.
Manage the server from any checkout using the same runtime home, where its log and PID are stored.
