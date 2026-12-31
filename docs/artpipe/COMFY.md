---
audience: caller
covers: [tools/artpipe/comfy*.py]
verified: 7752c897f
---
# ComfyUI
Read when: starting, checking or changing a ComfyUI server

## Runtime

`./art comfy health` reports readiness, ownership and queue depth. `./art comfy start --job JOB` uses the job’s required flags and returns [template links](COMFY-WORKFLOWS.md). Artpipe checks the pins with `./art comfy verify`. The managed server uses a node allowlist to protect the environment from automatic dependency changes.

Use `./art comfy preflight JOB` to check live nodes, connections and model choices without submitting work. Use `./art comfy triage MANIFEST` and `./art status MANIFEST` for prompt failures. A timeout can leave a prompt running. Follow status before resubmitting. `./art comfy reconcile MANIFEST` collects eligible completed prompts after the runner exits and requires an idle queue for non-mesh steps. See [run recovery](RUNS.md#status-and-recover) and [the queue](QUEUE.md).

With `batch_size` above 1 the first result keeps its regular path. Use `./art status RUN --outputs` for filenames and reference another member as `@step/batch/0002/pass-01.png`, replacing `step` and the filename with the actual step ID and file. See [output selectors](CHAINING.md).

## Environment

A canary is a small validation render compared with a saved reference.

ComfyUI is managed through `./art comfy`, never pip or git (policy in [DECISIONS.md](DECISIONS.md)). <!-- policy -->
Only the owner gives `--approve NOTE`. <!-- policy -->

`./art comfy update` and `./art comfy node` run the change gate, which can install into a stage and render even without `--apply`. Use trusted code. Check the licence, source, scripts and package changes before approval. The gate requires approval for unlisted origins, restricted or unknown licences, unsafe install behavior, requirements from outside PyPI, changes to installed or protected packages or output outside tolerance. Required approval for dependency changes stops the stage before installation. Read the reasons, skipped missing weights under `not_installed`, and the canary results. A diagnostic subset cannot pass the update gate. See `./art comfy update --help` before choosing which node pins to refresh.

Use a complete package pin file with `--packages FILE`. For a packages-only update specify the installed commit with `--to REF`. Use the installed commit and an HTTPS source when removing a node. `./art comfy sandbox --help` lists isolated trial, validation and promotion commands. Sandbox trials use their own environment and an exclusive lease. Voice tools have a separate rollback scope via `--voice-only`.

Prepare a separate named environment with `ARTPIPE_SANDBOX=NAME ./art comfy sandbox prepare`. Reuse the same variable for its `canary` and `run` commands. Use lowercase letters, digits and hyphens in `NAME`. A recorded device fault sends matching work to a prepared sandbox. Set `ARTPIPE_SANDBOX_FIRST_RUN=1` to also probe models without a recorded memory peak. Check `sandbox.log` in the run step.

For an offline change, stop the managed server only while idle. Applying an update saves a snapshot, switches the installation and verifies it. A failed switch rolls back. Preserve `data/artpipe/comfy/`, the local uv cache and the model targets of recorded links. Name the intended snapshot in `./art comfy rollback SNAPSHOT`. Use `./art comfy selfcontain` to preview placement repairs. Review `record_drift` and `stray_model_links`. It can repair paths and links, while changed pins and dirty files still need separate repair. See `./art comfy licenses` for installed terms and [the change record](../../comfyui.changes.md) for applied changes.

### Live switch

`--live --apply` stages first, then waits for affected cards and keeps waiting jobs’ places while servers switch. If the cards cannot be reserved together, the queues continue until another attempt. If startup fails, the switch restores the previous install. A run started during the switch can be refused. For live rollback use `./art comfy rollback SNAPSHOT --live` with an explicit snapshot.

Use `--accept FAMILY…` with approval to limit output changes to named families. A family missing its reference or using a changed probe needs a reference from the installed build. Use `./art comfy sandbox canary --record --live --families FAMILY…`. Rollback restores the recorded reference fingerprints. Supply the intended snapshot because rollback also creates one.

## Supplied graphs

Export a graph in ComfyUI’s API format. Keep it inside the project. Match node IDs to your export.

```json
{"goal":"comfygraph","graph":"graphs/tile.api.json",
 "set":{"1.width":256,"1.height":256},"save":{"tile.png":"2"}}
```

Plan with `./art plan JOB --save NAME`, check doctor and preflight, and read `graph.json` for provenance. [Register a named graph](EXTENSIONS.md#named-comfyui-graphs) to select it as `"engine": "graph:NAME"`.
