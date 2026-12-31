# 2D image quality benchmark

A fixed test set and scorer for Artpipe's base 2D generation. Use it to compare one method
against the baseline on the same briefs and seeds. It is dev and eval tooling, not an asset kind.

## Test set

`briefs.json` holds 37 original briefs across five styles (photo, blend, cel, paint, flat) and nine
subjects (A-pose, turnaround, face, hands, duo, prop, environment, texture, icon). Each brief has
3 to 6 yes/no checks (DSG/TIFA style) tagged by failure type, and the step fields that the
default route uses: the kind alias and its size, `tileable` for textures and `regions` on two duo
briefs, which routes them to SDXL. The other 35 use the Klein default. Every brief runs with the
four pinned seeds `17, 42, 101, 2026` at the kind's delivery size. Do not edit the
briefs or seeds after a baseline exists. Add a new file and a new baseline instead.

## Scores per image

| Measure | Tool | Licence |
|---|---|---|
| Check pass rate (`p_yes ≥ 0.5`) | Qwen3-VL-4B-Instruct, Yes/No logit softmax | Apache-2.0 |
| Preference | HPSv2.1 (open_clip ViT-H-14) | Apache-2.0 weights, MIT code |
| Hands, faces, A-pose angles | MediaPipe hand, face and pose landmarkers. Faces of plain-background figures are searched again in upscaled head crops | Apache-2.0 |
| Sharpness, clipping, blockiness | Laplacian variance at a 1024 px long edge | in-repo |
| Silhouette (plain backgrounds) | border-colour mask: border contact, fragments, mirror IoU, figure count | in-repo |
| Seam (textures) | wrap step over the median interior step | in-repo |

Thresholds are in `metrics.LIMITS` and copied into every scorecard. `failures` turns the
measures into tags such as `check:anatomy`, `cropped_at_edge` or `apose_off`. The scorecard ranks
these tags. Each run also records the plan, engine, models, sampler settings, GPU seconds per
graph and peak device VRAM (the whole GPU, shared with other resident models).

## Commands

From the checkout root, select a Python environment with the benchmark dependencies. Set `QUALITY2D_MODELS` to the benchmark weights directory, or use the `models/` directory under `ARTPIPE_DEV_ROOT` or `ARTPIPE_HOME`. A staged checkout can use the [staged launcher](../../../docs/dev/NVME-DEV.md) through `ARTPIPE_ART`.

```sh
# A/B: generate, score and compare one subset against the baseline (same briefs and seeds)
"$PY" eval/artpipe/quality2d/bench.py ab --label ab-steps8 --subject apose face --seeds 2 \
    --override '{"steps":8}'
# Chain a pass after generation; "$prev" is the previous step, "$prompt" the brief prompt
"$PY" eval/artpipe/quality2d/bench.py ab --label ab-detail --style photo --seeds 2 \
    --post '[{"kind":"repair","mode":"img2img","input":"$prev","prompt":"$prompt","denoise":0.3}]'
```

`ab` runs `generate`, `score` and `card` in turn.
Each also runs alone. `--dry-run` plans only, `--brief`, `--style`, `--subject` and `--seeds`
select a subset, and `--seeds 2` means the first two pinned seeds. A null in `--override` removes
a field. Runs resume: images already generated or scored are skipped. Scoring holds the shared
GPU lease through the broker, one chunk of up to 60 images at a time. `--device cpu`
avoids the lease but is slow for the VLM.

Outputs go to `output/validation/quality2d/LABEL/` in the runtime home:
`runs.jsonl`, `plans/`, `scores.jsonl`, `scorecard.json`, `SCORECARD.md` and `sheets/STYLE.png`.
The paired table compares each brief and seed with the baseline and gives wins, ties, losses and an
exact sign-test p-value. Never compare runs from different GPUs on seconds.

## Blinded review and agreement

```sh
"$PY" eval/artpipe/quality2d/bench.py blind --label baseline --out OUT/blind
"$PY" eval/artpipe/quality2d/bench.py agree --key OUT/blind-key.json --answers OUT/blind/answers.jsonl
```

`blind` copies images under random IDs with each brief, its checks and six review questions, and
writes the unblinding key beside the set rather than in it. The reviewer writes `answers.jsonl`
as described in `INSTRUCTIONS.md`. `agree` reports accuracy and Cohen's kappa for the VLM
checks (overall and per tag) and for each binary measure. It also gives the Spearman correlation of
HPS, check pass rate and defect-free share with the reviewer's 1 to 5 rating.
