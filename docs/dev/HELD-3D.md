---
audience: dev
covers: [tools/artpipe/held.py, tools/artpipe/areas.py, eval/artpipe/test_held_3d.py]
verified: 389757eb7
---
# Capability groups and the 3D switch
Read when: adding a kind, goal or chain, or hiding 3D in tests or an install

`tools/artpipe/areas.py` classifies every kind, goal and chain into `sound`, `video`, `3d`, `2d` or `shared`. `./art check` and `eval/artpipe/test_held_3d.py` fail on any unclassified entry.

## Hiding 3D

3D is enabled by default. Set `three_d=false` in installation settings or `ARTPIPE_THREE_D=0` for one command. Prefer the environment setting in linked worktrees.

When `three_d` is false:
- `steer.expand` and CLI commands reject 3D kinds, goals, chains, weights (`held.MODELS`, keeping `held.SHARED` `dino_v3_vit_l.safetensors` for 2D checks) and stages (`held.STAGES`; `manifold` stays available for 2D contours).
- `greybody` remains usable inside character steps `2-layers` and `3-base` (`held.INNER`). The character workflow stops after `3-base`.
- The [3D-off test suite](process/TESTING.md) sets `ARTPIPE_THREE_D=0` and uses `eval/artpipe/held_tests.txt`.
- `./art check` still validates 3D recipes via `held.opened()`.

## Classification rule

Outputs producing a flat image, sheet or layers belong to `2d` (`diorama`, `skybox`, `vfx3d`, `billboardfx`, `shadowproxy`, character steps 1–3). Shared checks and converters belong to `shared`.
