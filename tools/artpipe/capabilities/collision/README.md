# collision

Fit convex hulls or primitives to a static GLB.

Use a static, self-contained triangle model. On supported Linux, `./art setup --tools collision` installs the tools. The output fits each connected part in world coordinates. An open surface can produce multiple hulls and is measured by surface coverage. The fitted primitive model approximates the analytic shapes in `collision.json`.

Check sampled coverage and deviation alongside an overlay. Inspect gaps and hollow parts, especially where parts overlap or a collider bridges thin geometry.

## Review

Overlay hulls in world space. Check gaps, thin parts and filled cavities.

Run `./art describe collision --full` for fields, defaults, outputs and requirements.
