# machine

Build a mechanism from a picture reading or machine.json, bake one cycle and report detected overlaps.

Check the moving film as well as the still parts before you use it.

Supply the measured `reading.json` from [machine_read](../machine_read/README.md), or use `machine.json` with parts and relations. Keep related source files beside it. Coordinates are millimetres in the source frame, X right, Y away from viewer and Z up.

`machine.glb` has named parts, a baked cycle and joint pivots. Read `assumed` in `machine.json` for inferred depth, support and connections. Pass through the still comparisons and the motion before using the model. `report.json` gives `good` and `problems` with parts, penetration, frame and location. Fix spacing or clearance and rerun after a fault. Treat a passing sampled report as one check.

Plan with `./art plan '{"goal":"machine","input":"input/reading.json","seed":17}' --save mechanism`. `look` outputs reference views with scale and origin in the report.

## Review

Look at beside-NAME.jpg at full size, then at the film. Read problems in report.json.

Run `./art describe machine --full` for fields, defaults, outputs and requirements.
