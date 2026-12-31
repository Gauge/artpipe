---
audience: caller
covers: [tools/artpipe/placement.py]
verified: 4f35f1ff4
---
# Explicit model placement
Read when: a model does not fit the card

Omit `variant`, `weight_dtype` and `offload` to keep existing loaders and server behavior. Nothing is selected by available memory.
`./art models` lists profiles, sizes and costs in `cost_columns` order. `./art models NAME` includes changed slot pins, cost provenance, workload, supported methods and loader casts.
Use a profile ID as `model`, or pair a family with its `variant` ID. The separate brief field `variants` still counts seeded takes.

```sh
./art describe image
./art models klein-q4
./art plan '{"goal":"image","prompt":"A ceramic bowl","size":[1024,1024],"steps":12,"sampler":"euler","scheduler":"normal","model":"klein","variant":"klein-q4","offload":"encoder_cpu","seed":17}' --brief
./art plan '{"goal":"audio","mode":"sfx","prompt":"A soft click","offload":{"method":"server","flags":["--reserve-vram","2"]}}' --brief
./art doctor --job '{"goal":"image","prompt":"A stone tile","size":[1024,1024],"steps":12,"sampler":"euler","scheduler":"normal","model":"klein-bf16","offload":"lowvram"}'
```

## Placement and compatibility

- `encoder_cpu` sets the native CLIPLoader device for Anima, Klein or Stable Audio. Bundled SDXL, vision and GGUF encoders lack this input.
- `lowvram` requires `--disable-dynamic-vram --lowvram`. `novram`, `cpu`, `cpu_vae` and `dynamic` require `--novram`, `--cpu`, `--cpu-vae` and `--enable-dynamic-vram` respectively. Omit placement to use the server's implicit defaults.
- A method object can add `flags` for memory, cache, pinning or transfer controls. Flags apply to the entire shared server. Doctor compares requirements with its launch arguments. Jobs leave the server settings alone. Never stop or restart it while another job uses it.
- For example, `{"method":"encoder_cpu","flags":["--cpu-vae","--async-offload","2"]}` requests CPU text encoding plus two existing server settings.
- Native scaled FP8, NVFP4 and INT8 files use the default loader dtype. An explicit FP8 cast is uncalibrated and can change results. TRELLIS has no native block-count control.
- GGUF needs ComfyUI-GGUF and its Python package `gguf`. Register compatible denoisers or Qwen encoders in Anima or Klein with `./art register`. Check architecture and license independently.
- Offline installation checks use file sizes and local custom node dependencies. Use `doctor --job JOB --verify` for hashes and live node inputs. Registration resets costs when files change.
- To declare a local variant, supply `files` and optional per-slot `precision`, `source`, `license`, `budget` and `costs` to `./art register NAME FAMILY JSON`. Use the cost row format from `./art models klein`, including workload, method, hardware, source and whether the row is estimated. Typed rows may add `flags` and `weight_dtype`.

## Reading estimates

- Weights use unique pinned bytes rounded up to MiB. Peak estimates allow a full RAM mirror and 2 GiB working space on each active device. Activations, dequantization and larger operations may need more.
- The default comparison assumes resident weights. CPU placement moves the named component. Low and dynamic VRAM scenarios stream half the denoiser per forward, no-VRAM streams all of it. Low VRAM also places text encoding on CPU.
- Estimated slowdown versus the same resident variant assumes 24 GiB/s serialized transfers and 0.5 s per forward. CPU work, overlap, disk faults, cache hits and kernel differences can change it substantially.
- Baseline seconds use midpoints from the model assessment for Klein, TRELLIS INT8, SA3 SFX and Real-ESRGAN. `estimated_seconds` sums matching model times, excluding queue waits and other processing. Unknown timings or uncovered workloads give `null`.
- `./art host` reports available RAM and negotiated PCIe where known. Doctor warns on each resource independently. Estimates never block a run.
- Check these assumptions against the selected model's workload. After failure, recovery checks history and queue before planning unfinished steps. It never cancels live prompts.
