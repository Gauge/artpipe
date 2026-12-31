# pixelanim

Lock directional sprite clips to one texel grid, palette and edge treatment.

Supply the colour sheet, atlas metadata and view data from a single orthographic `dirsprite` run. The optional normal sheet must share that layout. Set `size` for the longest side in texels and choose a palette or fit `colors` across all poses. Use `max_shimmer` only after inspecting real one-pixel detail: alternating genuine detail can count as flicker.

Read pivot, timing, mirrored views and events from `25d.json`. Compare snapped and bilinear results in `motion.json` and look at the sprite at its intended scale.

## Review

Check creases, feet, silhouette clipping and flashes at native resolution.

Run `./art describe pixelanim --full` for fields, defaults, outputs and requirements.

## Known issues

- One-pixel features such as thin antennas and specular highlights can flicker across views even with a locked palette.
