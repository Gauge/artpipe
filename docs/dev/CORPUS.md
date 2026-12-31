---
audience: dev
covers: [tools/dev/corpus.py, tools/dev/corpus_calibrate.py, tools/dev/corpus_media.py, eval/artpipe/corpus/]
verified: 33f852f9c
---
# Validation corpus
Read when: selecting or maintaining validation inputs.

The [corpus manifests](../../eval/artpipe/corpus/) describe validation cases with stable IDs, tags and pinned media. Use `tools/dev/art-dev corpus --help` for available commands.

- `tools/dev/art-dev corpus sample dircheck --n 4 --seed 17` selects cases without copying media. Use more than one `--tag` to require every named tag. Keep the same seed and manifest revision when comparing implementations.
- Add `--stage` to verify and copy selected media into checkout-local scratch. Use the returned `input` path in the brief. When a case includes companion files, keep them beside the staged input.
- Use `tools/dev/art-dev corpus build --help` to prepare the corpus. The `--download` flag is for missing pinned originals. A normal build verifies the media and can rebuild missing derived cases.
- Use `tools/dev/art-dev corpus calibrate --help` to select inputs for measurement. Calibration reports the result of each check without setting new limits. Some checks require local tools or model files.

Record sources and licence terms with the fixtures. Use a new ID when changing the bytes of an existing fixture. Keep generated media and third-party originals out of Git where they belong to the local corpus.
