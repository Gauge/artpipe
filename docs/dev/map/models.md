---
audience: dev
covers: [tools/artpipe/model_*.py, tools/artpipe/weight_pins.py, tools/artpipe/fetch.py, tools/artpipe/civitai*.py, tools/artpipe/catalog*.py, tools/artpipe/portable.py, tools/artpipe/fit_rule.py, tools/artpipe/repro_canary.py, tools/artpipe/tune_metrics.py, tools/artpipe/tune_sweep.py, tools/artpipe/tune_tasks.py, tools/artpipe/aligned_review.py, tools/artpipe/download_licenses.py, tools/artpipe/load_order.py, tools/artpipe/weight_cache.py]
verified: 5cb620e86
---
# Models, downloads and catalogs
Read when: changing weight pins, model profiles, downloads, licences or tuning.

- `model_registry.py` reads pinned weight inventories. `model_records.py` manages source records and generated indexes. `model_profiles.py` connects model choices with loader settings.
- Offload transfer scenarios in `model_profiles.py` use reference durations of 6.5 s for Klein, 40 s for mesh, 3.5 s for sound effects and 2 s for upscale. Never assume those durations across other variants, devices or inputs. Estimates add a 2 GiB working set to resident weights with a separate system-memory allowance for streamed transfers. Inspect actual steps with `./art describe KIND --full` and `./art doctor --job JOB --full`. See [model placement](../../artpipe/MODELS.md#placement).
- `weight_pins.py`, `fetch.py` and `civitai*.py` handle pinned files and acquisition. `download_licenses.py` records licence entries. See the [licence ledger](../../artpipe/LICENSES.md).
- `tune_sweep.py`, `tune_tasks.py` and `tune_metrics.py` handle model comparisons. `repro_canary.py` checks reproducibility. `catalog*.py` indexes runs and reviewed outputs.
