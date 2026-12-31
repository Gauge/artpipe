---
audience: caller
covers: [tools/artpipe/model_registry.py]
verified: 4f35f1ff4
---
# Model families and portable workflows
Read when: a model swap is refused

Artpipe separates job specs (`workflows/artpipe/*.json`), data-only model profiles (`workflows/artpipe/models/`), SHA-256 lockfiles (`weights.lock.json`, `sdxl.lock.json`, `voice.lock.json`), and compiled ComfyUI API graphs (`pass-NN.api.json`).

## Model registry and rights

`./art models` lists profile and lock group IDs. `./art models mesh` and `./art models trellis2.int8` return component paths, byte counts, SHA-256 pins, sources and parent IDs without opening weights.
`./art doctor --job JOB` reports required profiles and auxiliary weights. Add `--verify` to check pinned hashes.

`commercial_use` describes weight use and `commercial_outputs` describes outputs. Each summary follows parent terms.
The summary reports `no` if any component says no, then `unknown` for missing reviews, then `conditional`, otherwise `yes`.
Read the individual terms and review input, voice and likeness rights separately.
The locked model table in the licence ledger uses the SHA-256 reviews in the component records under `workflows/artpipe/models/components/`.
Regenerate it with `./art models --write-licenses` after a lock or review change. Local profiles stay out of that table.

Run manifests retain the requested profiles in `models`. Each step records direct `selections` and its full license chain in `provenance.models`.
An automatic matte can omit BiRefNet when a mesh input already has alpha. The step's chain still includes verified upstream assets.
The runner checks every pin before use. For an unpinned local LoRA, doctor lists `unpinned` and the runner records its size and SHA-256 as `observed`.

## Check a profile swap

Use the [model swap commands](COMPATIBILITY.md) and read the selected profile
with `./art models ID`. Match the architecture, file slots, encoders and VAE.
Keep ControlNets, image adapters and LoRAs in the family they were trained for.
Check the profile's sampling requirements before rendering, especially for a
distilled model or a different precision. A matching file hash verifies the file
identity. Rendered results still need review.

For VRAM and weight formats see [model placement](OFFLOAD.md). For portable API
graphs see [supplied graphs](COMFY.md#supplied-graphs).
