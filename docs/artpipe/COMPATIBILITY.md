---
audience: caller
covers: [tools/artpipe/model_registry.py, tools/artpipe/installation.py]
verified: 7752c897f
---
# Model swaps
Read when: installing pinned weights or swapping a model

Check the exact dependencies with `./art doctor --job JOB` and `./art install --dry-run --job JOB`. Follow any returned fix command. The install preview’s `download_bytes` counts bytes still to fetch.

## Installing only the selected weights

Pass the saved name or the job itself as `JOB`. The preview uses its step selections. Use `./art licenses --download ID` to record a verified download by its log ID.

## Swapping a model

Use [model swap and registration commands](MODELS.md#swaps) to select a compatible variant and check terms before installing. The [compatibility reference](COMPATIBILITY-REFERENCE.md) explains slot matching, run provenance and portable graph checks.
