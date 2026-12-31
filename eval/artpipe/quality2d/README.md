# 2D image quality benchmark

Fixed test set and scorer for comparing base 2D generation methods on identical briefs and seeds (dev/eval tooling, not an asset kind).

## Test set and scores

`briefs.json` holds 37 original briefs across five styles (`photo`, `blend`, `cel`, `paint`, `flat`) and nine subjects (`apose`, `turnaround`, `face`, `hands`, `duo`, `prop`, `env`, `texture`, `icon`), each with 4–6 tagged yes/no checks and four pinned seeds (`17, 42, 101, 2026`). Two `duo` briefs use `regions` (SDXL); the other 35 use Klein. Never edit briefs or seeds after recording a baseline — add a new file and baseline instead.

| Measure | Tool | Licence |
|---|---|---|
| Check pass rate (`p_yes >= 0.5`) | Qwen3-VL-4B-Instruct Yes/No logit softmax | Apache-2.0 |
| Preference | HPSv2.1 (`open_clip` ViT-H-14) | Apache-2.0 / MIT |
| Hands, faces, A-pose angles | MediaPipe landmarkers (upscaled head crops on plain backdrops) | Apache-2.0 |
| Sharpness, clipping, blockiness, silhouette, seam | In-repo pixel checks (`metrics.LIMITS`) | in-repo |

Scorecards record `metrics.LIMITS`, ranked failure tags, plan/engine/sampler metadata, GPU seconds per graph and peak device VRAM. Never compare timings across different GPUs.

## Commands

Select a Python environment with benchmark dependencies and set `QUALITY2D_MODELS` (or use `models/` under `ARTPIPE_DEV_ROOT`/`ARTPIPE_HOME`; set `ARTPIPE_ART` for [staged development](../../../docs/dev/NVME-DEV.md)).

```sh
"$PY" eval/artpipe/quality2d/bench.py ab --label ab-steps8 --subject apose face --seeds 2 \
    --override '{"steps":8}'
"$PY" eval/artpipe/quality2d/bench.py ab --label ab-detail --style photo --seeds 2 \
    --post '[{"kind":"repair","mode":"img2img","input":"$prev","prompt":"$prompt","denoise":0.3}]'
"$PY" eval/artpipe/quality2d/bench.py blind --label baseline --out OUT/blind
"$PY" eval/artpipe/quality2d/bench.py agree --key OUT/blind-key.json --answers OUT/blind/answers.jsonl
```

`ab` runs `generate`, `score` and `card` (each also runs standalone; supports `--dry-run`, `--brief`, `--style`, `--subject`, `--seeds`, `null` in `--override` to drop fields, and automatic resume). Scoring holds the broker GPU lease in chunks up to 60 images (`--device cpu` avoids the lease). Outputs go to `output/validation/quality2d/LABEL/` (`runs.jsonl`, `plans/`, `scores.jsonl`, `scorecard.json`, `SCORECARD.md`, `sheets/STYLE.png` with paired win/tie/loss and sign-test p-values). `blind` randomises IDs and writes the key beside the folder; `agree` computes accuracy, Cohen's kappa and Spearman correlation against `answers.jsonl` (`INSTRUCTIONS.md`).
