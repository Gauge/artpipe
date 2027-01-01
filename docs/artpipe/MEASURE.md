---
audience: caller
covers: [tools/artpipe/workbench/measure.py, tools/artpipe/workbench/seen/*.py, tools/artpipe/workbench/sight.py]
verified: unverified
---
# Measure from pictures

Read when: measuring visible features or registering cameras.

Visible features need a scale and an anchored camera for absolute sizes. `meet` takes one pixel pair per registered view and `-` for a missing witness. The picture order writes `data/measured.json` and `data/marked.png`. Use `intake` for calibrated readings.

[Coordinate and evidence formats](../dev/3D-BUILDERS.md#coordinates-and-input-files)
