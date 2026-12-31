# lathe

Turn a profile into an editable solid prop.

Supply `profile` as at least two `[height,radius]` pairs or use `parts` for independent surfaces, bands, bosses and tubes. Heights for a whole profile span 0 to 1 and radii scale with its requested height. Use `./art route turntable` for the model plus mesh check and sprite flipbook. The editable Blender source stays with the run. Bundle the binary glTF asset.

See [the vase job](../../../../workflows/artpipe/lathe-vase.json), [the flask job](../../../../workflows/artpipe/lathe-flask.json) and [the lantern job](../../../../workflows/artpipe/lathe-lantern.json).

## Review

Check scale, silhouette and the ground pivot.

Run `./art describe lathe --full` for fields, defaults, outputs and requirements.
