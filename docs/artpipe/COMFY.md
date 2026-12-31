---
audience: caller
covers: [tools/artpipe/comfy*.py]
verified: 4f35f1ff4
---
# ComfyUI
Read when: starting, checking or changing ComfyUI

## Runtime

- `./art comfy health` reports readiness, ownership and queue depth at the configured address. `./art comfy start --profile default [--job JOB]` waits for /object_info and reuses a listener.
  Its `screens` are links to the [simple screens](COMFY-APPS.md) this server offers.
  Profiles are default, cache-none, highvram, lowvram, novram and cpu. A job adds its required server flags.
  A new server uses the ComfyUI install's `.venv` and checks for Torch before spawning.
  `--startup-timeout SECONDS` defaults to 600. One that misses it is stopped. `--idle-timeout SECONDS` enables idle shutdown (off by default).
  Starts load the [simple screens](COMFY-APPS.md).
  Artpipe uses ComfyUI's custom-node allowlist to exclude legacy ComfyUI-Manager. Its dependency fixer would modify the pinned environment.
- `./art comfy stop` requires a free GPU lock and verifies the managed PID and owner in output/comfyui.lock.
  It leaves the server running if the queue is busy or unavailable, or if ownership cannot be verified.
- `./art comfy preflight JOB` checks live node types, links, model filenames and choices without submitting.
  `./art run JOB` also checks the concrete graphs, including branches that depend on intermediate images.
- `batch_size` defaults to 1 on generative image, repair, mesh, music and SFX steps. The first result keeps its path.
  See `batches` for all results. Reference later members as `@step/batch/0002/pass-01.png` or the corresponding filename.
- `./art doctor --job JOB` reports advisory fit from a matching measured increase or profile facts, null when unknown.
  Manifest graphs record sampled device VRAM, active PyTorch VRAM and host RAM peaks in MiB. System figures include other processes and sampling can miss brief spikes.
- See [GPU queue](QUEUE.md) for `--priority` and cancellation. `--overlap-cpu` runs independent CPU work during rendering. `--timeout SECONDS` limits each prompt or Qwen wait (default unlimited).
- `./art status MANIFEST` and `./art comfy triage MANIFEST|PROMPT_ID` show prompt evidence and a shared server log tail.
  A wait timeout leaves ComfyUI running. A server that stops answering for about a minute ends the wait the same way. The prompt is never sent again by itself, and `./art status MANIFEST` names the command that collects its result. `./art recover MANIFEST` only plans. `./art retry MANIFEST` runs the remainder,
  reusing successful identical prompts. Both check queue and history first. If a restart erased a prompt
  from both, or the local server is not running, recover replans the unfinished step with its original seed. Retry still refuses an unknown prompt.
- `./art comfy reconcile MANIFEST` collects matched outputs without submitting after the runner exits. It requires completed history and, for non-mesh steps, an idle queue. Legacy records lack PIDs, so it checks for possible live CLI owners.

## Environment
```sh
./art comfy status
./art comfy verify
./art comfy snapshot
./art comfy licenses [--record]
./art comfy update --to REF [--nodes NAME@REF ...] [--packages FILE] [--apply] [--approve NOTE]
./art comfy node add|pin|remove URL@REF [--apply] [--approve NOTE]
./art comfy sandbox prepare [--packages FILE --approve NOTE]|status|node URL@REF|canary [--record]|run BRIEF|promote NAME|reset
./art comfy selfcontain [--models-only] [--apply]
./art comfy voice [--sox-only] [--apply]
./art comfy rollback [SNAPSHOT] [--voice-only]
```

`verify` and ComfyUI jobs in `doctor` check the Git, Python, pip and link pins in `comfyui.lock.json`.
ComfyUI is managed through `./art comfy`, never pip or git (policy in [DECISIONS.md](DECISIONS.md)). <!-- policy -->
`update` and `node` run the change gate. They **render even in dry runs**, so use trusted code only. Omit `--nodes` to keep pins. Bare `--nodes` refreshes all.
1. Pin the ref to a commit. Classify each changed repository's licence and origin (registry, core or local) and scan its scripts for install-time network calls, system changes, runtime installs and unknown hosts.
2. Clone the venv. Dry-run the requirements. New packages pass. Changes to installed packages, torch, CUDA or numpy major need approval.
3. Install into the stage. Render the canary for every engine family on port 8189 and compare with `data/artpipe/comfy/golden.json`.
4. With `--apply` and 8188 stopped at an idle moment, snapshot, switch, verify and log to `comfyui.changes.md`. A failed switch rolls back.
`--live --apply` does it beside running servers in one short window, and `--accept FAMILY…` limits an approval to named families: [Live switch](COMFY-LIVE.md).
Changes from registry, core or local origins under MIT, Apache, BSD or GPL-family licences pass automatically. AGPL is recorded for local use. Owner approval is needed for non-commercial, research-only or unknown licences, unlisted repositories, install-time network or system changes, runtime installs, unknown runtime hosts, requirements outside PyPI pins, changed installed packages and golden changes beyond tolerance.
Any approval reason stops before installing and lists every reason.
Only the owner gives `--approve NOTE`. <!-- policy -->
`--packages FILE` takes a complete `comfyui.requirements.txt` pin list. Use `--to` with the current commit to change packages alone. Changed pins require approval before downloading. To test separately, run `ARTPIPE_SANDBOX=NAME ./art comfy sandbox prepare --packages FILE --approve NOTE`, then `canary` or `run` with that variable.
Approved golden changes are recorded as new goldens. `data/artpipe/comfy/gate.jsonl` keeps every gate result.
The gate reports missing weights under `not_installed` and skips those families. Read the gate report before approving any unapplied result.
The gate reports which families ran, which have no probe and which differ from their golden results.
Use `--families` for diagnostics. A subset cannot pass the update gate.
The sandbox mirrors the lock in `data/artpipe/comfy/sandbox/` with its own venv clone. `sandbox run` prepares the graph and warms pinned weights in the file cache before queueing. Under its exclusive lease it drains 8188, frees the shared server's models, starts the sandbox on 127.0.0.1:8189 and runs the prompt. It reaps the sandbox before releasing the lease.
The runner sends any configuration with a recorded device fault to the prepared sandbox. With `ARTPIPE_SANDBOX_FIRST_RUN=1` it also sends a model's graphs there until a clean memory sample has been recorded; sandbox startup can use most of the 540-second budget, so this is off by default. Automatic probes write `sandbox.log` in the run step.
`sandbox node` applies the same policy. `sandbox run` takes a comfygraph brief and writes outputs and provenance to `sandbox/runs/`. `sandbox canary --record` records goldens from an unmodified mirror. `promote` runs the full gate.
Use HTTPS URLs and the installed commit for node removal. Voice installs and `rollback --voice-only` affect the separate voice tools. For an offline change or rollback, stop the managed server when it is idle. For an online change see [Live switch](COMFY-LIVE.md).
`selfcontain` previews local Python, relative links and root paths in `comfyui/extra_model_paths.yaml`. Use `--models-only` for YAML alone; it also repairs a YAML the lock does not record (an install from before the lock tracked it), the one drift it accepts, and every other drift still refuses. A full run also accepts drift in the placement facts it rewrites (Python location, link spelling, model links, model paths; listed in `record_drift`) and records them from the installation; pins and dirty files still refuse. When the shipped lock does not describe this machine, the result goes to the local lock `data/artpipe/comfy/comfyui.lock.json`, which `verify` then reads (`lock`), with `shipped_lock_differs` naming shipped pins it records differently. Full apply retires only identical aliases in `replace_file_links`. Review any remaining `stray_model_links` after restart.
Rollback accepts an ID from `data/artpipe/comfy/snapshots/` or defaults to the latest. Preserve `data/artpipe/comfy/` and the local uv cache. Snapshots record external model links with their original link text, resolved target, size and known SHA-256 without copying weights. Rollback checks that the recorded targets exist before changing the installation.
See [installation](SETUP.md) for the initial pinned environment.

## Supplied graphs

Export a graph from ComfyUI in API format. For this example, connect an
`EmptyImage` node numbered 1 to a `SaveImage` node numbered 2 and export
it to `graphs/tile.api.json` inside the project. Use the actual node IDs
if the export uses different numbers.

```json
{"goal":"comfygraph","graph":"graphs/tile.api.json",
 "set":{"1.width":256,"1.height":256},"save":{"tile.png":"2"}}
```

Save the brief to a JSON file. Plan it with `./art plan JOB --save NAME`,
then use `./art doctor --job NAME` and `./art comfy preflight NAME`.
Preflight checks the live nodes, inputs and pinned model choices.
See the preflight or run report for missing nodes or models and their next commands. `graph.json` records the provenance.

For reuse, install a named graph under the extensions directory and select it with
`"engine": "graph:NAME"`. Its manifest declares the accepted inputs, output files, node
classes and model records. The saved plan and run record pin its digest.
See the [named graph contract](EXTENSIONS.md#named-comfyui-graphs).
