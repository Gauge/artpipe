# openends

Open the closed ends of a cuff, sleeve, boot or trouser leg, so that a limb goes through a thin wall.

Results vary from one input to the next. Look at each one before you use it.

Use a cuff, sleeve, boot or other garment shell. Install the geometry tools with `./art setup --tools fracture` on supported Linux. Existing openings stay open. A cut that tears unrelated holes is refused.

For a sealed neck, use `neckline` with measured rows `[down,left,right]` as fractions of the front box and `depth` as a fraction of the side view. The cut must open one passage. Look through the result and compare the rim and wall with the source before fitting a limb.

## Review

Look into both ends: the way is free, the rim is even, the wall is thin and has no holes.

Run `./art describe openends --full` for fields, defaults, outputs and requirements.
