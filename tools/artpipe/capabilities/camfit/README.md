# camfit

Fit a centered pinhole camera and project a painting onto measured planes.

Supply the image, two or three orthogonal vanishing-axis groups with at least two measured segments each, and at least three noncollinear world-to-pixel `anchors`. Measurements use pixels from the upper-left edge and world metres, +Y up. Supply `focal_px` if two finite vanishing points are unavailable. Each projection plane needs three vectors: origin, first edge and second edge.

Plan the [measured scene job](../../../../workflows/artpipe/camfit.json) with `./art plan workflows/artpipe/camfit.json --save fit-demo`. For your own image, copy the job and replace the source and its measurements together. `max_error_px` gates anchor and line residuals. Read camera transforms in `scene.json`. Compare the original view and lateral preview to find uncovered edges. Hidden surfaces and lens distortion need separate treatment.

## Review

Compare reference.png with the painting, then inspect preview.webp for uncovered edges.

Run `./art describe camfit --full` for fields, defaults, outputs and requirements.
