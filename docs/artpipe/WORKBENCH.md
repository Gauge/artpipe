---
audience: caller
covers: [tools/artpipe/workbench/*.py, tools/artpipe/workbench/inside/*.py]
verified: unverified
---
# 3D workbench

Read when: choosing a 3D operation.

[Order a job](3D-JOBS.md) · [Native formats and constraints](../dev/3D-BUILDERS.md)

| What you need | Block | Guide |
| --- | --- | --- |
| Align photos and build a named model | `photosheet`, `build3d` | [Pictures to model](3D-FROM-PICTURE.md) |
| Build or fit solids from a form | `build3d` | [Forms](FORM.md), [tilt, thin edges and rough seeds](FORM-FIT.md) |
| Estimate a shape or colour from few views | `reconstruct`, `check3d`, `finish3d` | [One to three photos](ONE-PICTURE.md) |
| Recover irregular geometry | `build3d`, `partedit` | [Carved parts and relief](CARVED.md) |
| Compare, correct or fuse generated meshes | `oneshot.py` | [One-shot meshes](ONESHOT-3D.md) |
| Draft a round object from a calibrated cutout | `oneshot_turn.py` | [Turn a cutout](ONESHOT-TURN.md) |
| Transfer colour, bake maps or fit lighting | `finish3d` | [Finish](FITVIEWS.md) |
| Carry rust, worn paint and scratches from a sheet into the material | `finish3d` in `lights` mode | [Worn surfaces](WORN-SURFACES.md) |
| Locate visual differences or measure movement | `check3d` | [Checks](WORKBENCH-CHECKS.md), [preview](SHEET-PREVIEW.md), [differences](DIFFERENCES.md) |
| Edit named parts, split one skin or complete a cut | `partedit`, `separate3d`, `complete3d` | [Part edits](PART-EDIT.md), [split and fill](PARTS-3D.md) |
| Review point prompts, name support or paired open rims | `separate3d`, `complete3d` | [Names and open rims](PARTS-3D-INPUTS.md) |
| Edit or reduce a textured model | `partedit`, `finish3d`, `delivery3d` | [Textured edits](3D-TEXTURED-EDITS.md) |
| Check geometry and colour outside an edit | `verify3d` | [Verify](VERIFY-3D-EDIT.md) |
| Join parts reversibly or extract scene objects | `joints3d`, `scenepeel` | [Joints](3D-JOINTS.md), [scene peel](3D-SCENE-PEEL.md) |
| Check walls and prepare a print plate | `printprep` | [Print](PRINT-PREP.md) |
| Measure features or export precise parts | `measure3d`, `build3d` | [Measurements](MEASURE.md), [scripted builds](WORKBENCH-BUILD.md), [precision](PRECISION-SOLIDS.md) |
| Make stills, animated assets or lighter web models | `delivery3d`, `scene3d`, `rig`, `glbpack` | [Delivery](3D-DELIVERY.md), [asset workflows](workflows/3d.md) |

Use the [full offline test runner](../dev/TEST-RUN.md) to check a development checkout.
