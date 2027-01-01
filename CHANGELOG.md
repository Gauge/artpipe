# Artpipe 1.2

## Changes since 1.1.2

- Describe what you want with `./art route 'your goal'`. If several workflows fit, choose a first step from the menu. Save a plan with [`--receipt`](docs/artpipe/RUNS.md#plan-and-run) to get the job path and next check.
- After [reviewing a result](docs/artpipe/RUNS.md#review-a-finished-stage), use `./art saw RUN/STEP 'what I noticed'` to record your observations. Choose a follow-up step, accept the result for bundling or stop.
- Turn several photos of one object into a [draft reference sheet](docs/artpipe/PHOTO-SHEET.md). In the [3D workbench](docs/artpipe/WORKBENCH.md), edit named parts, transfer surface details and compare the model with the original views. Check the camera angles and dimensions before relying on the fit.
- Open GLB, OBJ, STL and PLY files in the [local browser viewer](docs/artpipe/VIEW3D.md) with `./art view3d`. Isolate parts, measure distances or compare two models from the same angle.
- Use [Print Prep](docs/artpipe/PRINT-PREP.md) to sample wall thickness, find intersecting surfaces and inspect the print plate before slicing.

## Faults mended

- Repeating the character layers step keeps earlier wardrobe backups and other characters’ run records. A refresh stops if it finds an unmarked, occupied work folder, another character’s files, symbolic links or hard links. Keep source characters outside `output/six`.
- [Queue cancellation](docs/artpipe/QUEUE.md) defaults to this checkout. To cancel another checkout’s ticket, use `--other-project` and type the full ticket ID in a local terminal.
- Artpipe [turns off usage reporting](docs/artpipe/SETUP.md#startup-privacy) before loading ONNX Runtime builds that use 1DS. This covers new Artpipe processes and the ComfyUI servers they start.
