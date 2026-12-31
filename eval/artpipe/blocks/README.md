# Block bench

One harness for every building block (docs/dev/design/OPERATIONS.md, section 5).
`tools/dev/art-dev bench BLOCK` (or `python eval/artpipe/blocks/harness.py BLOCK`) runs the block's suite on the
shared case sets, grouped by engine, caches each item by input hash, and writes `results.jsonl`,
`summary.json` and `summary.md` under `output/blocks/BLOCK/bench/` in the runtime home.

```sh
tools/dev/art-dev bench                       # list suites
tools/dev/art-dev bench transform --list      # items per engine, no run
tools/dev/art-dev bench transform --cases style=pixel_art|line_art,subject=object --engine cpu -j 8
tools/dev/art-dev bench cutout --engine birefnet --fresh
```

Exit status is 0 only when the suite's pass rule holds. Unit tests stay tiny and in the normal suite;
this bench is a separate command.

## Case sets

Each set is `data/artpipe/validation/<set>/manifest.json` (override the root with `--data` or
`ARTPIPE_VALIDATION`). Image files stay local and out of Git. A set or case marked `"local_only": true`
(trial characters, Civitai images, anything that may not leave this machine) is skipped unless the set is
named or `--include-local` is given. `--ship` runs on the shippable known-answer set instead
(`eval/artpipe/shipset/`, materialised under `data/artpipe/shipset/`, output in `bench_ship/`); a runtime home
with no validation sets falls back to it. Two schemas are read:

- `artpipe.char_validation_manifest/1`: the existing character set (`chars/`), read as the character row.
  `clean_image` becomes `image`, `cutout_image` becomes `cutout`, `known_bad` is passed through.
- `artpipe.block_cases/1`, for every other set:

```json
{"schema": "artpipe.block_cases/1", "set": "objects", "created_at": "...", "builder": "eval/artpipe/blocks/corpus.py",
 "cases": [{
   "id": "flat_vector_lamp",                 // unique within the set; the harness prefixes "objects/"
   "style": "flat_vector",                    // photoreal semi_real painterly cel_anime flat_vector line_art pixel_art toon_3d (others allowed)
   "subject": "object",                       // character | object | scene | texture | synthetic
   "image": "cases/flat_vector_lamp/image.png",
   "cutout": "cases/flat_vector_lamp/cutout.png",   // optional RGBA with the subject's alpha
   "masks": {"shade": "cases/.../shade.png"},       // optional named masks or part layers
   "files": {"truth": "cases/.../truth.png"},        // optional extra known-answer files
   "props": {"size": [w, h], "mode": "RGBA", "alpha": "none|binary|soft", "bit_depth": 8,
             "palette": false, "grid": 4, "periodic": true},
   "tags": ["thin_lines", "soft_edge"],
   "source": {"kind": "generated|procedural|collected", "recipe": {...}, "url": "...", "sha256": "..."},
   "licence": "CC0-1.0"}]}
```

Normalized case dicts given to suites carry `id` (`set/id`), `set`, `style`, `subject`, absolute
`image`, `cutout`, `masks`, `files`, plus `props`, `tags`, `source`, `licence` and `known_bad`.

## Suite interface

`eval/artpipe/blocks/<block>/suite.py`:

```python
BLOCK = "transform"
CODE = ("tools/artpipe/transform.py",)      # implementation files; changes invalidate the cache
RULE = {"kind": "exact"}                    # or {"kind": "model", "single": .70, "within": .95, "group_min": .75,
                                            #     "catch": .90, "false_fail": .10}
PARALLEL = True                             # CPU suites may be split over -j worker processes; or a set of
                                            # engines, e.g. {"cpu"}, so model groups stay serial
VARIABLES = [{"name": "alpha", "values": ["none", "binary", "soft"], "why": "failure it targets"}]

def items(cases, ctx):        # -> iterable of item dicts (JSON-serialisable; they form the cache key)
    yield {"case": case["id"], "variant": "scale_lanczos_x0.5", "engine": "cpu",
           "seed": 17,                       # optional; seeds of one variant share "variant@seedN" prefix
           "params": {...}, "vars": {"alpha": "soft", "op": "scale"},
           "expect": "pass",                 # "fail" = planted defect; "targets" names the check that must catch it
           "targets": None}

def run(item, ctx):           # one item -> {"checks": [check, ...], **extra}
    ...
# or, to load a model once per engine and batch:
def run_group(engine, items, ctx):          # yields (item, {"checks": [...], ...}) for each item
    ...
```

Optional item fields: `retry` (seed rank above 0; the row counts only toward the within-seeds rate, so the
single-seed rate stays the first seed's) and `role: "control"` (a known-good output, such as the known answer
itself; counted only as a clean case in check validation, which then uses controls instead of model rows).
`run_group` may return `{"skip": "reason"}` for an item, for example a retry seed after an earlier seed passed;
skipped rows count nowhere.
`RULE["advisory_unvalidated"] = True` demotes a check that misses the catch or false-fail bar in the run (plants
present) to advisory: it stays in the tables but no longer decides rows or the block. A suite may also name
`ADVISORY = ("check", ...)` for checks it validated elsewhere and found wanting (model-only runs have no plants).

`ctx` holds `root` (validation root) and `cases` (all cases by id). The harness sorts engines with
`cpu` first, runs each engine's items together, and never interleaves engines, so a model suite
loads its weights once per run. Errors are caught per item (or per group for `run_group`) and reported.

A check is `{"name": "roundtrip_mae", "value": 0.31, "op": "<=", "limit": 1.0, "unit": "levels"}`.
The harness fills `pass` and a normalized `margin` (positive inside the limit) unless the suite sets
them. An item passes when it has at least one check and every check passes.

## Summary and decision

`summary.json` holds pass rates by style, subject, set, engine, variant and every `vars` key; the
within-seeds rate (an input passes if any seed passes); check validation (planted defects caught per
check, clean false fails per check); measure ranges with limits; the worst cases (failures first, then
smallest margin); variable coverage (declared values, values exercised with item counts, missing
values); and the decision:

- `exact`: every clean item passes, every check catches at least 90% of its planted defects and fails
  no clean item.
- `model`: single-seed rate at least `single`, within-seeds rate at least `within`, no style or subject
  group below `group_min`, every check catches at least `catch` of its planted defects and fails at
  most `false_fail` of clean items.

The block's `output/blocks/BLOCK/REPORT.md` is written by its owner from `summary.md` plus judgement.
