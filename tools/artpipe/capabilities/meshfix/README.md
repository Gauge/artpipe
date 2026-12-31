# meshfix

Repair a static GLB: weld seams, drop loose bits and double faces, close holes, or rebuild it as one solid.

Work on a static binary glTF (`.glb`) copy without skins, clips or morph targets. Default repair keeps materials and sound faces. Read `fix.json` before continuing. Residual faults in `remaining` are reported and do not themselves stop the step. Set `max_hole` when openings are intentional. A filled patch is flat.

Use `solid: true` only when you need one repaired solid. It keeps the base colour only: relief, gloss and glow maps are lost. Check gaps and thin parts before sending the result to another step.

## Review

Look into former holes from several sides and check that thin parts are still there.

Run `./art describe meshfix --full` for fields, defaults, outputs and requirements.
