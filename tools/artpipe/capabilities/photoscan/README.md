# photoscan

Register measured photos and fuse overlapping depth estimates into a textured metric GLB.

Use undistorted same-size opaque photos from a fixed lens under stable lighting. Keep the subject static. Supply camera intrinsics in pixels, a bounds box in front of every camera, and measured world targets with image positions. Use metres with +Y up and at least four well-spread visible targets per view. Supply a separate holdout and independent test distances.

Read `scan.json`, `prediction.png`, coverage and distance errors before reuse. Holdout points test scale and pose. The held-out image does not contribute to fusion. Holes, seams and unsupported surfaces can remain. `meshprep` may rescale the result or fail on open geometry. For a controlled bake supply a registered closed target and, when needed, a matching cage.

## Review

Compare the held-out photo with prediction.png, its coverage and the independent distances. Check disconnected parts, holes, UV seams and scale before meshprep.

Run `./art describe photoscan --full` for fields, defaults, outputs and requirements.

## Known issues

- Dark, glossy or featureless surfaces and stepped geometry can leave gaps or multi-millimetre distance errors.
