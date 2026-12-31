# Block bench

Shared harness for building-block suites (`docs/dev/process/NEW-BLOCK.md`). `tools/dev/art-dev bench BLOCK` (or `python eval/artpipe/blocks/harness.py BLOCK`) runs items grouped by engine, caches by input hash, and writes `results.jsonl`, `summary.json` and `summary.md` under `output/blocks/BLOCK/bench/` in the runtime home. Exit status is `0` only when the suite's pass rule holds; unit tests stay in the normal offline suite.

```sh
tools/dev/art-dev bench                       # list suites
tools/dev/art-dev bench transform --list      # items per engine, no run
tools/dev/art-dev bench transform --cases style=pixel_art|line_art,subject=object --engine cpu -j 8
tools/dev/art-dev bench cutout --engine birefnet --fresh
```

## Case sets

Sets live at `data/artpipe/validation/<set>/manifest.json` (`--data` or `ARTPIPE_VALIDATION` overrides; media stays local and out of Git). Sets or cases marked `"local_only": true` are skipped unless named or `--include-local` is set. `--ship` runs on the shipset (frozen known-answer set at `eval/artpipe/shipset/`, materialised in `data/artpipe/shipset/`, output in `bench_ship/`; used as fallback when no validation sets exist).

Supported schemas:
- `artpipe.char_validation_manifest/1` (`chars/`): maps `clean_image` -> `image`, `cutout_image` -> `cutout`, preserving `known_bad`.
- `artpipe.block_cases/1`: `cases[]` entries with `id` (prefixed `set/id`), `style` (`photoreal`, `semi_real`, `painterly`, `cel_anime`, `flat_vector`, `line_art`, `pixel_art`, `toon_3d` or custom), `subject` (`character`, `object`, `scene`, `texture`, `synthetic`), `image`, optional `cutout`, `masks`, `files`, `props` (`size`, `mode`, `alpha`: `none|binary|soft`, `bit_depth`, `palette`, `grid`, `periodic`), `tags`, `source`, `licence`.

## Suite interface (`eval/artpipe/blocks/<block>/suite.py`)

Declare `BLOCK`, `CODE` (invalidates cache on edit), `RULE` (`{"kind": "exact"}` or `{"kind": "model", "single": .70, "within": .95, "group_min": .75, "catch": .90, "false_fail": .10}`), `PARALLEL` (`True` or set of parallel engines), `VARIABLES`, `items(cases, ctx)` (JSON-serialisable dicts with `case`, `variant`, `engine`, optional `seed` grouped under `variant@seedN`, `retry` counting only toward within-seeds rate, `role: "control"` counted only as clean in check validation, `params`, `vars`, `expect`: `"pass"|"fail"`, `targets`), and `run(item, ctx)` or `run_group(engine, items, ctx)` (`ctx` provides `root` and `cases` by id) returning `{"checks": [...]}` (or `{"skip": "reason"}`).

- Each check is `{"name", "value", "op", "limit", "unit"}`; the harness fills `pass` and normalized `margin`.
- `RULE["advisory_unvalidated"] = True` demotes checks that miss catch/false-fail bars to advisory (reported without deciding rows); `ADVISORY` lists pre-known advisory checks.
- Engines run grouped (`cpu` first) so each model loads once. `summary.json` reports rates by style/subject/set/engine/variant/`vars`, within-seeds rate, check catch/false-fail rates, worst cases, variable coverage and decision (`exact`: 100% clean pass, >= 90% catch, 0% false fail; `model`: meets `RULE` thresholds). Write `output/blocks/BLOCK/REPORT.md` from `summary.md`.
