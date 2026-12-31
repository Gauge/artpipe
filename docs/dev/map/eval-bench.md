---
audience: dev
covers: [eval/artpipe/, tools/artpipe/gap_cluster.py, tools/artpipe/gap_corpus.py, tools/artpipe/gap_diag.py, tools/artpipe/gap_embed.py, tools/artpipe/gap_report.py, tools/artpipe/gap_repro.py, tools/artpipe/gap_sheets.py, tools/artpipe/liked_sweep.py]
verified: 5cb620e86
---
# Evaluation and bench
Read when: changing validation fixtures, offline tests, block suites or scored acceptance runs.

- The [test guide](../process/TESTING.md) explains development tests. Tests live under `eval/artpipe/` and are named `test_*.py`.
- `eval/artpipe/blocks/harness.py` runs block suites. Each suite supplies cases and checks. See the [bench interface](../../../eval/artpipe/blocks/README.md) and the [bench process](../process/BENCH.md).
- Use the [shipset (frozen known-answer set)](../../../eval/artpipe/shipset/README.md) for known-answer cases and [acceptance](../ACCEPTANCE.md) for end-to-end caller tasks.
