# meshsplit

Split a GLB into named parts by loose piece, by material, or by a cutting plane.

Supply a static binary glTF (`.glb`) without skins, clips or morph targets. Choose `loose` for disconnected geometry, `material` for separated materials or `plane` to cut a joined shell. For a capped plane cut use a closed source. Check `parts.json` and the cut borders.

`parts.glb` holds named nodes in place for `meshparts` or `rig` with `rigid_parts`. The files under `pieces/` keep each part in the same place for assembly or individual export.

## Review

Colour the parts and look at the borders. Check that no part is only a sliver.

Run `./art describe meshsplit --full` for fields, defaults, outputs and requirements.
