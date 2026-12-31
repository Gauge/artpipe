# skybox

Generate a 2:1 sky panorama and six cube faces, with rear-join repair and inspection.

Describe the 360° projection, horizon and subject. Check requirements for your job with doctor. Inspect the rear join and both poles. If the join is visible, repainting its band can bridge detail crossing it. `redraw: false` only balances colour and blends the outer columns. A branch or cable can still be cut even if the average scores pass.

`quality.json` separates the outer-column seam, broader joins, band boundaries and polar deviation. Use `max_seam`, `max_join` and `max_pole` when those need to gate the result. Inspect objects across the join and any clipped polar strips. Cube faces use +Y up with −Z at panorama centre. To resample a panorama for scene lighting, see [environment](../environment/README.md).

## Review

Turn the panorama half around and look at the join in the middle and at the band around it: sky colour, horizon, things that should meet. Then look at both polar faces for pinching.

Run `./art describe skybox --full` for fields, defaults, outputs and requirements.

## Known issues

- Low horizons can bow across side cube faces, and faint colour steps can appear near the rear join.
