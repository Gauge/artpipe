---
audience: caller
covers: [tools/artpipe/model_registry.py]
verified: 7752c897f
---
# Model families and portable workflows
Read when: a model swap is refused

## Model registry and rights

Read `./art models ID` for the profile, components, sizes and exact pins. `./art doctor --job JOB` shows step dependencies. Add `--verify` to rehash the pins. [Model terms](MODELS.md#downloads-and-licences) distinguish permission to use the weights from permission to use outputs.

Run manifests retain requested profiles under `models`. Step `selections` names direct model use and `provenance.models` includes upstream and inherited terms. For example, mesh reconstruction can omit automatic matting when the image already has alpha. An unpinned local low-rank adaptation file appears as `unpinned` in doctor, while the run records its size and digest as `observed`.

## Check a profile swap

Use the [swap commands](MODELS.md#swaps) and read the selected profile with `./art models ID`. Match the architecture, slots, encoders and variational autoencoder. Keep ControlNets, image adapters and low-rank adaptations in their compatible families. Check the profile’s sampling requirements, especially when changing distillation or precision. A matching hash identifies a file. Review the rendered result before use.

For memory and weight formats see [placement](MODELS.md#placement). For portable ComfyUI graphs see [supplied graphs](COMFY.md#supplied-graphs).
