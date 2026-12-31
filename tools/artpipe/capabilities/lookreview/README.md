# lookreview

Compare variants with a reference and a brief using local Qwen3-VL 4B.

Read when: comparing candidate images against a reference and brief with local Qwen3-VL 4B (`install.lock.json` installed under the runtime home).

## Usage and modes

Supply `takes`, `brief` and either a single `reference` or a pool in `references` with `shortlist` (ranks references per take by Qwen3-VL-Embedding-2B cosine similarity using `qwenembed` weights before judging each selected pair). Optional `look` checks the reference digest and adds style/palette; optional `qa` matches paths from a `qacheck` report.

```sh
./art plan '{"goal":"lookreview","reference":"$image","takes":["$candidate"],"brief":"Four frames of a warm particle burst in a two by two grid.","seed":17}' --inputs '{"image":"input/ref.png","candidate":"input/take.png"}' --save look-check
./art doctor --job look-check
```

Run `./art run workflows/artpipe/lookreview.json` (or `workflows/artpipe/shortlist.json`) for bundled examples. `device` defaults to `cpu` (22,000 MiB system memory); `device: cuda` uses the shared render lock (from 10,400 MiB video memory for two 1024 px views, plus 5,300 MiB for shortlist; cap sent pixels with `max_edge`).

## Thresholds and limits

`max_drift`, `min_adherence` and `min_ocr` (requires `expected_text`, case-sensitive after whitespace normalization) gate every take; `min_confidence` flags estimates for human review. Omit `expected_text` to transcribe without gating.

Model judgments are not ground truth (22% disagreement on a 91-case local check): drift (0 identical, 1 unrelated) can mis-score distinct images or small edits (flagged when pixels disagree), and cosine shortlisting can miss matches.

## Review

Read review reasons, inspect source images and check the transcription manually.

Run `./art describe lookreview --full` for fields, defaults, outputs and requirements.
