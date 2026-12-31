# clothbake

Bake pinned triangle cloth against moving spheres into mesh frames and directional sprites.

Results vary from one input to the next. Look at each one before you use it.

Use metres and +Y up. Mesh indices start at zero. Pins stay fixed while the solver projects free vertices off moving spheres. Review stretching, visible proxy intersections and last-to-first displacement in the report. Each sheet row holds one angle at a fixed scale. Inspect pin drift and fast crossings before use.

The optional `solver: "newton"` needs manual Linux installation. Plain setup does not install it. Use the pinned package instructions in the full description.

## Review

Watch the sheet at the requested fps. Check proxy crossings, pin drift, edge-on visibility and wrap displacement.

Run `./art describe clothbake --full` for fields, defaults, outputs and requirements.

## Known issues

- Fast motion or tight clearance can still produce triangle intersections; check collision counts in the report.
- Thin or loosely constrained panels can over-stretch for stiff fabrics such as canvas.
