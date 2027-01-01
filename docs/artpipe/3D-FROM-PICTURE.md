---
audience: caller
covers: [tools/artpipe/workbench/*.py, tools/artpipe/workbench/inside/*.py]
verified: unverified
---
# Build a 3D model from pictures

Read when: starting from object photographs.

## Measure with one picture or a full sheet

Use [the photosheet order](PHOTO-SHEET.md) to turn **two or more** uncropped photos into a rough draft. Use one camera at one zoom and anchor scale with a known size. Leave `fill` at zero to leave unseen areas open. Review the camera fit, coverage and geometry before using the draft to build a model. For one picture, see [single-view options](ONE-PICTURE.md).

Use `sheet_views.json` as an inferred guide when you [propose a form](FORM.md). For fitting and measurement, use calibrated cameras with their prepared photos and check dimensions against known measurements. Use [a script](WORKBENCH-BUILD.md) when measurements or contact geometry require explicit construction.

## Finish and check the delivery

Use an unlit base-colour swatch when available, or estimate colour and roughness from several views and check a render under matching lights and exposure, since lit pixels include shading and reflections.

[Finish](FITVIEWS.md) and [check](WORKBENCH-CHECKS.md) against the registered evidence. Keep the source photos, form and checks with the final GLB.
