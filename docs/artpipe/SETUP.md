---
audience: caller
covers: [tools/artpipe/setup_runtime.py, tools/artpipe/setup_settings.py, tools/artpipe/setup_tools.py, tools/artpipe/art_config.py, tools/artpipe/paths.py]
verified: 4f35f1ff4
---
# Install Artpipe
Read when: installing, configuring endpoints or hardware

Beside `art.py`, run `./art setup --guided` on Linux or
`art setup --guided` on [Windows](SETUP-WINDOWS.md). It shows the downloads
and offers to start the picture screens. Rerun it to keep your answers and resume.
See [runtime folders](WORKTREE.md) for worktrees and isolated runtimes.

```sh
./art setup                       # first-run questions for your user (downloads, storage, use)
./art setup --set downloads=yes model_storage_gb=200 commercial_use=no --by user
./art setup --unattended          # when nobody can answer
./art setup --tools --job JOB     # only tools missing for this job
./art setup --tools sprite        # only tools missing for the default sprite goal
./art models --plan upscale       # preview a capability's default weights
./art setup upscale               # missing tools and weights for upscale
./art install depth cutout        # add more capabilities later
```

`./art setup` prints unanswered questions in `ask` with their choices, facts and `set` command,
or `complete: true` and `settings` once answered. Follow the next command in `start`.
Answers live in `data/artpipe/setup.json` (or `ARTPIPE_SETUP_FILE`).

`--unattended` fills unanswered fields with `downloads=yes` and `commercial_use=unsure`.
It sets the model storage limit to the space already used by models plus half the current free
space on the models filesystem, rounded down to 0.01 GiB.
It rounds up to cover installed models if needed. Plan and doctor report when this cap blocks
a download, the minimum cap setting and any additional filesystem space required. Jobs with the
weights already installed can run above the cap. Existing setup answers are retained.
Defaults are recorded as `by: caller` with `pending_owner_confirmation: true`.
When the owner is available, store their confirmed or revised values with `./art setup --set ... --by user`.

Installs emit compact progress JSON on stderr and one result on stdout. Each tool stage checks
free space against its estimated peak additional footprint before running. Setup reports the
failing stage and byte counts if space is short. Check `ok`, `hardware` and `install_plan`
when installing weights. Use `./art install --dry-run --job JOB` to preview the exact pins, then follow `setup_fix_cmd` for tools and `fix_cmd` for weights.
A `model_paths_restart` notice means ComfyUI needs a new model search folder. When the managed server is idle,
use its `stop_cmd`, repeat the install to register the folder, then use its `start_cmd`.
Rerun the same command after interruptions. It reuses verified tools, partial archive
downloads and the local uv cache. Move aside a conflicting unmanaged tool only after review.
For existing ComfyUI drift use `./art comfy verify` and the ComfyUI maintenance commands.
Use `./art licenses --download ID ...` with verified download IDs from the runtime's
`data/artpipe/downloads.jsonl`. It records the local file, source, licence, size and digest
in the checkout's licence ledger. The tool only accepts IDs with a verified download record.

- [Tool pins](../../setup.lock.json) cover uv, CPython, portable Blender, GPL FFmpeg,
  and the worker environments under `packages/`. The launcher finds them locally.
- Small tools have their own stages (`cli`, `ktx`, `gltfpack`, `manifold`, `collision`, `lipsync`, `colordeliver`,
  `fontatlas`). `cli` installs a small CPU Python environment (`packages/cli`, under 1 GiB)
  for CPU tools (`fx`, `uisound`, `voice`) without ComfyUI or CUDA.
  `fontatlas` compiles and needs cmake, a C++ compiler, FreeType and libpng headers.
- ComfyEnv installs [locked](../../comfyui.lock.json) core, nodes and frozen requirements.
  This stage takes about 10 GB on disk and some minutes.
  Its `extra_model_paths.yaml` registers the root `models/` folders without file links. Setup records local placement separately from the ComfyUI lock.
- Model weights are requested only for a named kind or job without `--tools`.
- CPU jobs and Blender CPU renders work without CUDA. Use [host diagnostics](HARDWARE.md) to check a card and [CPU and Blender settings](CAPACITY.md) to check those tools. Optional inputs can change the backend. CUDA jobs need an NVIDIA driver 580 or newer, which PyTorch cu130 requires.
  AMD, Intel and CPU-only hosts report those kinds unavailable. Weights and a running
  ComfyUI are separate prerequisites. Use `./art doctor --plan upscale` or
  `./art doctor --job JOB` before rendering.
- Provide system libraries and `espeak-ng` for Kokoro as needed. Some extra tools
  still need [manual setup on Windows](SETUP-WINDOWS.md).
  Automatic setup excludes macOS and ARM.

## Remove Artpipe

Run `./art comfy stop` for the ComfyUI instance this installation manages.
Copy anything you want to keep from `output/` or `comfyui/output/` elsewhere, then delete the Artpipe folder.
Tools, caches and installation links live inside the runtime folder, which can be shared or configured separately.
On supported Linux systems, systemd starts a temporary `artpipe-comfyui.service` user service and may keep its journal entries after it exits.

## Configure

The route catalogue and `describe` work offline. `route GOAL` reads free GPU memory and can ask local ComfyUI how much model cache it holds (two-second limit). `config` and `doctor` give endpoint probes a two-second budget. When ComfyUI times out, they return available facts and report `comfyui_busy`. Hardware probes have a separate budget.

`./art config` prints detected facts (devices, free disk, ComfyUI address and version), every
non-default setting with the layer it came from, the endpoint behind each role, and `problems`
with fix hints. Most callers need only the setup answers. Set the rest only when a goal needs it:

```sh
./art config --set gpu_device=cuda:1                       # multi-GPU hosts only
./art config --set small_gpu_device=cuda:0                 # optional: finder/matte card
./art config --set endpoints.comfy.url=http://127.0.0.1:8190 endpoints.comfy.location=local   # another port here
./art config --set endpoints.vlm.type=openai endpoints.vlm.url=https://HOST/v1 \
  endpoints.vlm.model=NAME endpoints.vlm.key.env=VLM_KEY endpoints.vlm.location=third-party \
  roles.vision=vlm                                         # intake description, vlm check
./art config --set endpoints.vlm.terms.accepted_by=user --by user   # after your user accepts its terms
./art config --set roles.judge=vlm                         # optional reviewer
./art config --set roles.gate=vlm                          # optional, an unproven hint on pictures (see picture-review.md)
./art config --explain roles.describe                      # one key; --full lists all; --json-schema prints the schema
```

Layers, lowest first: defaults, `data/artpipe/setup.json`, a project file
(`data/artpipe/extensions/projects/NAME/config.json`, chosen with `--project NAME` or
`ARTPIPE_PROJECT`; `ARTPIPE_EXTENSIONS` moves the folder), environment variables, then job fields.
Projects can also set step defaults and user-check limits. Discover installed manifests with
`./art describe extensions` and see the [extension contracts](EXTENSIONS.md).
`ARTPIPE_VLM_URL`, `ARTPIPE_VLM_MODEL`, `ARTPIPE_VLM_KEY_FILE` and `ARTPIPE_VLM_KEY_PATH` define the
endpoint `env` for `vision` and `judge`; `ARTPIPE_COMFY_URL` and `COMFY_PORT` set the ComfyUI address.
An `http` loopback `ARTPIPE_COMFY_URL` counts as local, like `COMFY_PORT`. For a tunnel store `endpoints.comfy.url` with `endpoints.comfy.location=self-hosted`; a location holds only for its stored address.
`civitai_sfw` (default false; `ARTPIPE_CIVITAI_SFW`) is the opt-in SFW filter for Civitai queries and its cache.
`civitai_key_file` (`ARTPIPE_CIVITAI_KEY_FILE`) names a file holding a Civitai API key, read only by the gap-research collector and sent only as an `Authorization` header.
Keys are referenced (`key.env`, or `key.file` with optional `key.path`) and never stored or printed.
OpenAI-compatible endpoints have a `max_tokens` completion budget (default 32768),
`temperature` for the first attempt (default 0), and a `timeout` in seconds for each attempt,
counted from sending the request (default the larger of 1200 and `max_tokens` / 25: 1311 s for the
default budget). 25 completion tokens per second is the slowest rate measured on a local thinking
reviewer; set a longer `timeout` for a slower endpoint. Set `endpoints.NAME.retry_temperature=0.6`
when the endpoint supports temperature sampling on retries. Otherwise the retry keeps the
initial temperature. The server selects the default reasoning effort.

Every endpoint declares `location` (`local`, `self-hosted` or `third-party`); a loopback address is
not proof, since a tunnel looks the same.
Only your user can declare `operator` with `--by user`. Use `self` for their own machine or server and `third_party` for a hosted API.
Record `metered=false` with `--by caller` when you know the endpoint has no per-token or per-request cost. Use `true` for a metered endpoint or `unknown` when its costs are unclear.
Both facts are bound to the URL host and require an explicit declaration. Config shows each endpoint's metering fact, who recorded it, and when; doctor shows it for endpoints that need terms or have a recorded fact.
```sh
./art config --set endpoints.vlm.operator=self --by user    # your own server, LAN or tunnel; ask your user first
./art config --set endpoints.vlm.metered=false --by caller
```
Sending inputs needs recorded user acceptance of terms, except for the built-in `local` endpoint, a ComfyUI on this host (`COMFY_PORT` or `endpoints.comfy.location=local`), an endpoint with user-declared `operator=self`, or an endpoint with `metered=false` recorded for its URL host by the caller or user; `metered=true` or `unknown` keeps that rule. <!-- policy -->
A failing endpoint is reported, never replaced. Only a loopback ComfyUI on this host is managed by `./art comfy`; for
one with its own folders, set `endpoints.comfy.shared_files=false` so inputs are uploaded and outputs copied back.

## Two NVIDIA cards

Use `./art host` to identify cards. Choose the card explicitly with
`./art config --set gpu_device=cuda:N` or set `ARTPIPE_GPU_DEVICE` for each
command. Leave `CUDA_VISIBLE_DEVICES` unset. Torch sees the selected card as
`cuda:0`. Keep the same selector for plan, doctor, server start and run.
The default server ports are 8188 for the first card, then 8190, 8191 and so
on. If you supply server URLs, give each card a distinct port.

Each card has its own GPU queue and memory measurements. Concurrent jobs share
system RAM. If needed, set `small_gpu_device=cuda:M` to place supported finder
and matte workers on another card.
