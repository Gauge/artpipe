---
audience: caller
covers: [tools/artpipe/model_registry.py, tools/artpipe/installation.py]
verified: 4f35f1ff4
---
# Model swaps
Read when: installing pinned weights or swapping a model.

## Installing only the selected weights

Run `./art doctor --job JOB` for fit and missing pins. Follow its `fix_cmd`.
Use `./art install --dry-run --job JOB` to check pins and preview downloads.
`download_bytes` counts bytes still to fetch. Use `./art licenses --download ID` with IDs from the verified download log.

## Swapping a model

Klein is the default for instruction edits. Choose `edit_model: "flux3-klein"` to use FLUX.3 where the operation supports it. The FLUX Kommunity License requires qualifying users to stay below USD 5 million in gross annual revenue with affiliates for commercial production outputs. Check its content-filter and provenance conditions before use. Use the route and model records to check availability,
memory and terms for the operation you need.

1. Run `./art models` to find IDs and `./art models ID` for components, pins, and the terms for weights and outputs.
2. Run `./art derive JOB --model ID --step STEP --save NAME` and `./art doctor --job NAME`. A profile swap must match the loader, encoders and VAE.
3. For local weights, use `./art register --help` to pin files and declare terms. Treat the profile as render-unverified until tested.

See the [family matrix, installation details and portable graph checks](COMPATIBILITY-REFERENCE.md).
