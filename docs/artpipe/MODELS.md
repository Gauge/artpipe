---
audience: caller
covers: [tools/artpipe/model_*.py, tools/artpipe/fetch.py, tools/artpipe/catalog*.py, tools/artpipe/tune*.py, tools/artpipe/ways.py, tools/artpipe/upscale.py, workflows/artpipe/model-terms.lock.json]
verified: 4f35f1ff4
---
# Models
Read when: choosing, swapping, tuning or downloading models

## Listing models

Run `./art models` to list base families (`base`), locally registered profiles (`profiles`) and lock groups (`groups`), plus a per-name index of licence, weight-use and output rights. `variants` gives the weight size, install state and cost rows of each profile whose family declares precision, with those row columns named once in `cost_columns`.

With `NAME`, show one model's detail: loader slots and their ComfyUI folders (`slots`), every component's path, byte count and SHA-256 pin, and cost rows with the workload they assume. A family that declares precision also reports the supported offload methods (`offload`), precision and the loader casts (`weight_dtype`). Add `--local` to list the unclassified weight files in each model folder; it needs a `NAME`, and a GGUF-capable slot also lists `.gguf` files.

With `--plan KIND`, inventory the downloads a kind needs. Required and optional weights share one `models` list, optional entries marked `optional`, totalled as `disk_bytes`, `download_bytes`, `optional_disk_bytes` and `optional_download_bytes` beside `free_bytes`, the `tools` prerequisites and a `fix_cmd`. Add `--model NAME` to swap a compatible default profile, or use `--job JOB` or `--component ID...` in place of kinds. `--plan` refuses a positional model name, `--local` and `--write-licenses`.

With `--tasks`, show tested model choices per 2D character task: `base_image`, `hand_repair`, `crop_repair`, `turn_step` and `expression`. Name tasks to filter, or omit the names for all; an unknown name is an error. Each task lists tested models with pass rates, GPU seconds, VRAM use, device fit and licence terms, and the report adds the configured `host` and `storage` facts. The table merges the checked-in `workflows/artpipe/character2d/tasks.json` with your own sweep results.

With `--write-licenses`, refresh the locked model table in `docs/artpipe/LICENSES.md`. Run this after a lock or review change. Local profiles never enter that shared table.

With `--for GOAL`, shortlist installed and downloadable models for a goal or step. Combine with `--ref IMAGE` (steer by reference), `--style TAG`, `--family FAMILY`, `--model MODEL`, `--type TYPE` or `--commercial`. `--style`, `--family` and `--ref` need `--for GOAL`; `--for` refuses `--search`, `--priors`, `--fetch`, `--tasks`, `--plan`, `--local`, `--write-licenses`, `--job` and `--component`.

With `--search`, search public Civitai models and LoRAs; each result reports its `nsfw` flag as a fact. Filter with `--type`, `--base`, `--tag` or `--commercial`, order with `--sort`, and cap results with `--limit`. Add `--inspect-headers` to read remote `.safetensors` headers.

With `--priors TARGET`, inspect Civitai priors, prompt style, safetensors header and by-hash match for an ID, URL, hash or file.

Civitai queries are unfiltered unless you opt in with `--sfw` or `./art config --set civitai_sfw=true`.

Add `--offline` to use only local cache and installed records.

## Swaps

Register a local variant with `./art register NAME FAMILY '{"files":{"slot":"filename.safetensors"},"license":"check"}'`. The ID must be new. Override only declared family slots with existing files inside the runtime home; `sampling` also accepts `distilled`, `steps`, `cfg`, `sampler`, `scheduler`, `clip_skip`, `prediction`, `zsnr` and `shift`. The command pins SHA-256 and byte count and returns `declared, render unverified`. Verify loader, encoders, VAE and sampling before rendering. <!-- history-ok -->

Klein is the default for supported picture changes. Where `edit_model` offers `flux3-klein`, select it by name and check fit. The FLUX Kommunity licence allows qualifying production use below $5 million in gross annual revenue including affiliates. It requires content filtering and provenance metadata. Busy scenes can still fail with either model.

A GGUF weight needs ComfyUI-GGUF and its `gguf` package. `./art models NAME` names them under `requires` and reports the profile not installed without them.

Derive a new job with a different model using `./art derive workflows/artpipe/prop.json --model klein-bf16 --step object --save prop-alt`. Doctor may report that the named variant needs more memory than your card has. Without `--step`, `derive` rewrites only the steps that already run a model of that family; a controlnet profile takes `pose` steps instead. `--step ID` switches one step and fails when that step's kind cannot run the family. `--set` overrides step fields other than `id`, `kind`, `engine` and `model`.

An `upscale` step's model profile is the step's `variant`; with `method` `auto` and no `tile_size` it is `hfa2k-plksr` (`upscale` for `style` `line_art`); otherwise the profile is `upscale`. When the step's engine is CPU (`lanczos`, `bicubic` or `nearest`, which `auto` also takes for a shrink, for pixel art it can read when planning) the step resolves to no profile, so no upscaler weights are selected for it.

The compatibility matrix has one row per model family in [COMPATIBILITY.md](COMPATIBILITY.md): loader, graph, profile swap rules, swap checks and primary sources. List the family IDs with `./art models`.

## Tuning

`./art tune MODEL` measures settings for one model on this host, and only when you call it. Start with `--plan-only`: it gathers priors, builds the candidate set and estimates GPU minutes without rendering. `--max-gpu-minutes` caps the run (default 15). A promoted profile reaches a job only as a sampling overlay: it fills sampling fields the step leaves unset and never switches model variant, precision, offload placement or device. Pass `--no-tuned` to `./art plan` (or `derive`, `recover`), or set `use_tuned_profile: false` on a step, to ignore it. Other modes, all listed by `./art describe tune`:
- `--compare MODEL...` runs finalists on identical cells;
- `--check-drift` re-renders a stored anchor;
- `--reproduce` checks a model against its published Civitai examples;
- `--task cutout|hands` adds that block's checks, stored apart as `<target>__BLOCK.json`;
- `--refs IMAGE...` tunes against your own references (Klein and SDXL only). It is stored separately and decided by render health; likeness to the references is reported but never decides. A `--refs` run also writes a `likeness_control` block into the tuned profile: DINOv3 reference cosines, the share of cells where the own reference beats every other reference, and a `siglip` sub-block giving the same figures for SigLIP so400m render-to-reference cosine plus the share of cells at or above `match_min_cosine`. That sub-block is marked `advisory`, and reports `measured: false` with an install command when the SigLIP so400m weights are absent (`./art install --component siglip-so400m`). With fewer than two references the whole block reports `measured: false`. `./art describe tune` states the measured rates and scope.
- `--sweep SPEC --out DIR` runs a 2D character task across models and records the results for `./art models --tasks`. A recorded row is not replaced by weaker evidence (preliminary, or fewer cases) unless you pass `--replace-recorded`; the old row stays in its `history`. `--describe-sweep` prints the spec and policy, `--dry-run` prints the plan only and `--no-record` skips the overlay. <!-- history-ok -->

Tuned profiles store locally measured recommendations. `./art models NAME` adds their date, confidence, promoted status, stale host flag, recommended settings and ranking when present, and a stale host adds a `retune_command`.

Ranges of liked pictures live in `workflows/artpipe/tuning/civitai_defaults.json` (plan and route use first-pass ranges; FLUX.1 uses `guidance` with `cfg` 1). See [picture model evidence](PICTURE-EVIDENCE.md) for what the survey and tests can tell you.

## Downloads and licences

Model downloads check the user's permission and free disk space before transferring. Read `data/artpipe/setup.json` for the `downloads` setting (`yes`, `no`, `ask_each_time`) and the `model_storage_gb` cap; a missing answer stops the fetch and says to run `./art setup`. When downloads are set to `ask_each_time`, the command requires `--user-confirmed` after asking the user. The cap counts every file byte under `models/` and `comfyui/models/`, counting a shared inode once.

Runs and installation checks share SHA-256 results keyed by resolved path, device, inode, size, modification time and change time. `./art doctor --job JOB` lists `missing_or_changed` and `unpinned` weights. `./art doctor --verify --job JOB` rehashes the selected pinned files and refreshes the cache.

Fetch a `.safetensors` model with `./art fetch REF` or `./art models --fetch REF`. The reference can be a Hugging Face shorthand (`ORG/REPO[@REV][/FILE.safetensors]`), a Hugging Face URL, a Civitai shorthand (`civitai:MODEL_ID` or `civitai:version/VERSION_ID`) or a Civitai URL. Add `--as ID` to register under a model ID (default derived from upstream). Override the detected weight slot type with `--type` or base model family with `--base`.

The fetch command verifies the SHA-256 and file size in an isolated `python -I` subprocess, never unpickling, and refuses a redirect or `Content-Disposition` naming another format. It downloads into a brand-new empty folder, inspects the safetensors header, then records provenance and licence terms without a licence gate. Fetch and register store one JSON record per model ID under `data/artpipe/models/records/` in the runtime home. Each download logs to `data/artpipe/downloads.jsonl`. Record its source and licence with `./art licenses --download ID` using the exact download-log ID.

Only an exact SHA-256 digest inherits reviewed terms from the shipped component records. Each review records `commercial_use` (weight use) and `commercial_outputs` (output rights). The summary follows parent terms: `no` if any component says no, then `unknown` for missing reviews, then `conditional`, otherwise `yes`. Read the individual terms and review input, voice and likeness rights separately.
