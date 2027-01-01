---
audience: caller
covers: [tools/artpipe/model_*.py, tools/artpipe/fetch.py, tools/artpipe/catalog*.py, tools/artpipe/tune*.py, tools/artpipe/ways.py, tools/artpipe/upscale.py, workflows/artpipe/model-terms.lock.json, tools/artpipe/placement.py]
verified: 7752c897f
---
# Models
Read when: choosing, swapping, tuning or downloading a model

Use `./art route GOAL` for a way to do the task and `./art models --for GOAL` for a shortlist. `./art models NAME` lists loader slots, required components, exact pins, terms and applicable cost rows. For tested character tasks use `./art models --tasks`. See `./art models --help` for search and local cache options. Civitai results use its safe-for-work filter only when requested.

## Swaps

Choose a compatible profile and check its architecture, encoders, variational autoencoder and sampling. Use ControlNets, image adapters and LoRAs only with the model family they were trained for. `./art derive JOB --model NAME --step STEP --save ALT` changes one step. Without `--step`, it changes matching family steps. Run `./art doctor --job ALT`. See [model compatibility](COMPATIBILITY-REFERENCE.md).

To pin a local variant, use `./art register NAME PARENT '{"files":{"SLOT":"filename.safetensors"},"license":"LICENSE"}'`. Pick a new `NAME`. Map at least one loader slot from `./art models PARENT` to an existing file inside the runtime home. An optional `sampling` object accepts `distilled`, `steps`, `cfg`, `guidance`, `sampler`, `scheduler`, `clip_skip`, `prediction`, `zsnr` and `shift`. Use `./art register --help` for other metadata. Review renders before trusting the variant.

Klein is the default for instruction edits. Select `edit_model: "flux3-klein"` explicitly where supported. Check fit and the FLUX Kommunity License: the registered terms limit qualifying commercial production to below $5 million in annual gross revenue including affiliates, with content filtering and provenance metadata.

## Placement

Artpipe uses the requested model and placement. Use `model` for a profile or pair the family with `variant`. The plural `variants` sets seeded takes where supported.

Check a profile’s `offload` methods, loader `weight_dtype` choices and cost workloads with `./art models NAME`. A GGUF weight needs ComfyUI-GGUF and the Python `gguf` package. `encoder_cpu` requires a compatible separate text encoder. An explicit weight cast can change results.

An `offload` object has `method` and optional `flags`. The `server` method requires flags. `./art comfy start --job JOB` uses the job’s required flags. For a manually managed server, match `lowvram` with `--disable-dynamic-vram --lowvram`, `novram` with `--novram`, `cpu` with `--cpu`, `cpu_vae` with `--cpu-vae` and `dynamic` with `--enable-dynamic-vram`. Flags affect the whole shared instance. Doctor checks them against the running server. Never stop or restart it while another job uses it.

Compare the cost row’s workload, device, precision and placement against your job. Missing timings or peak data are unknown. The model catalogue’s illustrative transfer costs assume a full system-memory mirror, 2 GiB workspace, serial transfers at 24 GiB per second and half a second per forward pass. They exclude processor encoding, transfer overlap and weight decoding. Check system memory as well as graphics memory. After an error use [run recovery](RUNS.md#status-and-recover).

## Tuning

Start with `./art tune MODEL --plan-only` for candidate settings and time. Without it the command generates pictures on the card. `--max-gpu-minutes` (default 15) is no hard limit: once the first round has used it up, the second round runs one seed instead of three. `./art describe tune` lists measurement and promotion options. Promoted sampling fills unset fields only on steps with `use_tuned_profile: true` and does not switch the model, device or placement. `./art plan --no-tuned JOB` ignores it. Reference likeness is advisory in reference tuning. See [picture evidence](VISUAL.md#what-the-picture-model-evidence-covers) for how to use measured ranges.

## Downloads and licences

Use `./art install --dry-run --job JOB` for exact pins and `./art doctor --verify --job JOB` to rehash selected files. Use `./art fetch REF` for Hugging Face or Civitai safetensors references. Production fetch checks the user’s `downloads` setting, model storage cap and free space. For `ask_each_time`, get consent and use `--user-confirmed`. This also applies to model downloads by `./art install`, `./art setup KIND` and `./art setup --job JOB`. Fetch stages files in a fresh folder, validates the header and digest in isolated Python and never unpickles. An ID that already names another file is refused: pass a new one with `--as`. Reject other download formats. Record verified downloads with `./art licenses --download ID` using `data/artpipe/downloads.jsonl`.

`commercial_use` covers using weights and `commercial_outputs` covers the output. Reviewed terms attach by exact file digest and depend on parents. Read individual terms and check input, voice and likeness rights separately. Use `./art models --write-licenses` after changing locked components or terms. Local profiles stay out of the shared licence table.
