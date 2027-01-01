---
audience: caller
covers: [tools/artpipe/workbench_jobs.py, tools/artpipe/workbench_run.py]
verified: unverified
---
# Order 3D jobs

Read when: ordering a workbench operation.

Pick a block in the [workbench index](WORKBENCH.md). For example, use `./art route photosheet` for the photo sheet brief. The short description lists the modes and which fields each requires. Use `--full` for the complete contract. In the brief, replace each `$` file placeholder with a checkout-relative path, or pass the name without `$` and its path in the JSON object for `--inputs`. Save the plan and run doctor on the returned job name before starting it. See the [photo sheet example](PHOTO-SHEET.md).

Use `@STEP/NAME` within a job and `@RUN:STEP/NAME` across runs. Get names from status with `--outputs`. Keep views, archives and scene pieces with the records that refer to them.

A pass covers only the recorded checks. A fail names a disagreement. Not checked means evidence is missing or the operation only proposed or measured something. Read `evidence` for details. If doctor names a missing tool or model, use its next action.
