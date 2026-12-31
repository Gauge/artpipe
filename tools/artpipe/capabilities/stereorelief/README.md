# stereorelief

Triangulate the visible surface of a calibrated horizontal stereo pair.

Supply same-size left and right photographs in that order. Use a rectified, centred stereo pair or specify camera calibration including the left-to-right translation in metres. Check texture and separation between the views. There is no reconstruction behind the visible surface or hole filling.

`depth.tif` stores axial depth in metres, zero for missing depth. `confidence.png` is zero for rejected matches. The relief model uses left-camera coordinates, +Y up and −Z forward. Inspect depth discontinuities before using it.

## Review

Inspect depth discontinuities, unsupported bridges, matching errors and texture alignment.

Run `./art describe stereorelief --full` for fields, defaults, outputs and requirements.

## Known issues

- Low-contrast, hazy or untextured subjects can drop out or take on the background depth.
