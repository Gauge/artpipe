---
audience: caller
covers: [tools/artpipe/workbench/oneshot_turn.py]
verified: unverified
---
# Turn a cutout around its upright axis

Read when: a single calibrated view shows a plausibly turned object.

```sh
python tools/artpipe/workbench/oneshot_turn.py photo.png --pitch 24 --extent-mm 180 --out draft.glb
```

Use an orthographic cutout with binary alpha and a transparent margin, up to 512 pixels on either side. Give its known elevation from 0 to 45 degrees and longest projected extent. The matching camera looks toward the origin from positive Z at that elevation, with Y up. The unlit draft keeps the cutout’s appearance in that view and carries broad colour onto the back. The report carries the canvas and scale needed to match the view, mirror overlap and the share of the outline supported by a turn about the upright axis.

Treat weak turn evidence or a visible handle, opening, irregular branch or unique mark as reasons to inspect the draft from another angle. Hidden depth, interiors and markings remain guesses.
