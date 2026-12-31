# haircards

Cluster guide curves and build textured tapered ribbons with root weights.

Read when: clustering 3D root-to-tip guide curves into tapered textured hair ribbons (`cards.glb`) with root weights and coverage/overdraw checks.

## Build hair cards

Supply root-to-tip guide polylines in metres (+Y up) via a JSON `input` file or inline `guides` array. Runs on the processor.

```sh
./art plan '{"steps":[{"id":"hair","kind":"haircards","input":"input/guides.json","cards":16,"segments":8,"width":0.06,"taper":0.15,"around":[0,1.6,0],"color":"#4a3525","tip_color":"#6e5038","max_gap":0.15}]}' --save hair-cards
```

- **Geometry and orientation:** clusters guides into `cards` ribbons (`segments` lengthwise, `width` metres at root, `taper` tip fraction). Orient ribbons with `normal` (default `[0,0,1]`) or radial `around` (`[x,y,z]` head centre). Set `join: true` with one ordered guide per card to weld shared edge positions across a continuous sheet (keep unrelated clumps separate).
- **Textures and checks:** `cards.glb` carries straight alpha and `_ROOT_WEIGHT` (`1` root → `0` tip); set `color` (and optional `tip_color`) or omit for tintable white strips (`strip` `[w, h]` pixels). `direction.png` encodes world root-to-tip vectors as `(v+1)/2` linear RGB. `coverage.png` checks `angles` yaw views (red = gaps, amber = overdraw), gated by optional `max_gap` and `max_overdraw`.

## Review

Inspect tips and root alignment, then compare the geometric gap proxy with visible alpha holes.

Run `./art describe haircards --full` for fields, defaults, outputs and requirements.

## Known issues

- Gaps between ribbons can remain visible without an underlying scalp mesh, especially across fringes.
