---
audience: caller
covers: [tools/artpipe/sheet.py]
verified: 4f35f1ff
---
# Labelled sheets with `./art sheet`
Read when: laying pictures out side by side for review

## Owner checkpoint sheets

`./art sheet LAYOUT --out DIR` writes a large labeled sheet from a small JSON layout, so one character can be followed from its source to the final 3D result. A layout has `title`, `columns` and `rows`; a row has a `label` and `cells`. A cell is a path, `@RUN:step/output` (or `@step` with a layout `run`), or an object with `image`, `caption`, `empty`, `overlay` (outline of another image's silhouette) and `difference`. `--out` is a `.png` path, or a folder that gets a dated PNG, `latest.png` and `latest.jpg`. A row with `from` takes the first filled row marked `best` from another layout, or the first filled row if none is marked (`pick` can select a row index or `best`); if no row is available it becomes an empty row, so a journey sheet rebuilds from the others. Relative paths sit under the runtime home. Figures keep their aspect, are never upscaled, and carry their true size in the caption. A missing or unbuilt image draws as a labeled empty cell and is listed under `missing` (pass `--strict` to fail instead). Text may be in any script this machine has a font for; characters without one show as their code, such as [U+16F00], and are named under `warnings`. Set `"coordinates": true` to letter the columns and number the rows like a spreadsheet; each cell in the sheet's JSON gets its `cell` name (`B3`). A cell `border` (`#RRGGBB`) draws a thick frame, for example red around a failing check.

Use the same view columns on every sheet: source, front, three-quarter front, side, three-quarter back, back. Close-up sheets may use their own. Build one sheet per checkpoint, each with a labeled row per method or attempt and a caption of method, model, seed and date:

| # | Checkpoint | Shows |
| --- | --- | --- |
| C0 | Source | The source illustrations and the corpus references for each view |
| C1 | Reference set | The generated A-pose turnaround, and the face, expression, hand and hair close-ups |
| C2 | Stripping | Per view: full, without accessories, without hair, bodysuit body, then hair, clothing and accessories alone; and each named object alone and removed |
| C3 | Body 3D | Base body renders beside the bodysuit references, with a silhouette overlay row |
| C4 | Parts 3D | Hair, clothing and accessories alone, then fitted on the body; each named object alone and removed |
| C5 | Assembled 3D | The full textured character under the reference rows, plus rows that match the 3D to each reference with overlay, difference and scores |
| C6 | Rig and motion | Posed frames that show deformation |
| C7 | Face | Reference expressions against 3D expressions |
| Journey | All stages | The best row of each checkpoint, with a labeled empty row for any stage not built yet |
