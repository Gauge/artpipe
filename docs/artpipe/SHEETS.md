---
audience: caller
covers: [tools/artpipe/sheet.py]
verified: 7752c897f
---
# Labelled sheets with `./art sheet`
Read when: laying pictures out side by side for review

## Layout and command

`./art sheet LAYOUT --out OUT [--strict]` renders a labeled comparison sheet from a JSON layout file, inline JSON or `-` (standard input). A layout takes `title`, `columns` and `rows` (up to 160 rows, 16 columns, 400 million pixels), with optional `run`, `base`, `flatten` and `coordinates`.

Each row has `label` and either `cells` or `from`. A cell is a path, `@RUN:step/output` (`@step` with a layout `run`), or an object with `image`, `caption`, `empty`, `overlay` (silhouette outline of another image), `difference` and `border` (`#RRGGBB` frame). A `from` row imports the first filled `best` row (or first filled row; override with `pick` and column indices in `take`) from another layout or set registry, falling back to an empty row when none is built so a journey sheet rebuilds incrementally.

Relative paths resolve under the runtime home (or `base`). Passing a `.png` path to `--out` writes that file, its `.jpg` preview and `.json` report; passing a folder writes a timestamped PNG plus `latest.png` and `latest.jpg`. Images keep aspect ratio, are never upscaled and show their true pixel size in captions. Missing images render as labeled empty cells and appear under `missing` (`--strict` fails instead). Uncovered Unicode glyphs show as `[U+...]` and appear in `warnings`. `"coordinates": true` labels columns A, B, … and rows 1, 2, … and writes `cell` names (`B3`) into the JSON report.

## Checkpoint sheets

Use consistent view columns (`source`, `front`, `three-quarter front`, `side`, `three-quarter back`, `back`) across character sheets, with one row per attempt captioned by method, model, seed and date:

| # | Checkpoint | Shows |
| --- | --- | --- |
| C0 | Source | Source illustrations and corpus references per view |
| C1 | Reference set | A-pose turnaround plus face, expression, hand and hair close-ups |
| C2 | Stripping | Per view: full, without accessories, without hair, bodysuit, then isolated and removed items |
| C3 | Body 3D | Base body renders beside bodysuit references with silhouette overlays |
| C4 | Parts 3D | Hair, clothing and accessories alone and fitted, plus isolated/removed objects |
| C5 | Assembled 3D | Textured character under reference rows with overlay, difference and scores |
| C6 | Rig and motion | Posed frames showing deformation |
| C7 | Face | Reference expressions against 3D expressions |
| Journey | All stages | Best row of each checkpoint, with labeled empty rows for unbuilt stages |
