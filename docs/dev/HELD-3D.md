---
audience: dev
covers: [tools/artpipe/held.py, tools/artpipe/areas.py, eval/artpipe/test_held_3d.py]
verified: 4f35f1ff4
---
# Capability groups and the 3D switch
Read when: adding a kind, goal or chain, or hiding 3D in tests or an install

`tools/artpipe/areas.py` is the single list of all kinds, goals and chains by group (`sound`, `video`, `3d`, `2d`, `shared`). `./art check` and `eval/artpipe/test_held_3d.py` fail when a new kind, goal or chain is not classified there.

## Hiding 3D
3D is offered by default (`three_d=true`). One install-level setting hides it:

```sh
./art config --set three_d=false     # stored in data/artpipe/setup.json, on by default
ARTPIPE_THREE_D=0 ./art route mesh   # for one command
```

Linked worktrees share the setup file, so the environment variable is the safer way while other checkouts run.

When `three_d` is false:
- `steer.expand` and CLI commands refuse 3D kinds, goals, chains, weights (`held.MODELS`, except `held.SHARED` `dino_v3_vit_l.safetensors` used by 2D checks) and stages (`held.STAGES`; `manifold` stays offered for 2D contours).
- `greybody` stays usable inside character steps `2-layers` and `3-base` (`held.INNER`), and `./art character` stops after `3-base`.
- `tools/dev/art-dev test --three-d-off` runs the suite with `ARTPIPE_THREE_D=0` against `eval/artpipe/held_tests.txt` ([options](TESTING.md)).
- `./art check` still validates 3D recipes through `held.opened()`.

## Classification rule
What gives a flat picture, sheet or layers stays in the 2D group (`diorama`, `skybox`, `vfx3d`, `billboardfx`, `shadowproxy`, character steps 1 to 3). Shared helpers such as checks and converters belong to the shared group.
