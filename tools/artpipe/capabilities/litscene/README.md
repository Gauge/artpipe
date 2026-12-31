# litscene

Check sprite contact and cast shadows on a neutral plane.

Supply a sprite or a `25d.json` package with the selected frame. Optional tangent normals use +Y up. Set the visible crop height in metres and yaw in degrees. Check the grounded pivot and light direction by comparing `lit.png` with `unshadowed.png`. Both images and the scene record are eligible for bundling.

## Review

Check the feet for gaps, shadow direction and normal orientation.

Run `./art describe litscene --full` for fields, defaults, outputs and requirements.
