# objectviews

Crop pictures of one object from two to four sides to one shared scale for a mesh, and record the way back.

Give `front` and one or more of `left`, `back` and `right` from the same camera distance or enlargement. Keep framing and pose consistent. Read `views.json` for the shared crop and scale. Inspect the crops before feeding them to the corresponding view inputs of [mesh](../../../../docs/artpipe/kinds/mesh.md).

## Review

Look at the four crops: same object, same height, nothing cut off, only one of a pair.

Run `./art describe objectviews --full` for fields, defaults, outputs and requirements.
