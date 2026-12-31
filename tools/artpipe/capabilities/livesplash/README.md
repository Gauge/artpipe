# livesplash

Animate named parts of one layered picture in a browser splash that opens from disk.

Results vary from one input to the next. Look at each one before you use it.

Read when: turning an aligned sRGB layer stack (from [layerise](../layerise/README.md) or [layerfill](../layerfill/README.md)) into an offline HTML splash page that opens directly from disk.

## Animate from a part tree or layer map

Pass `layerset` (and optional `still` for comparison). Choose either tree-driven motions (omit `motions`) or explicit layer effects (`motions`; cannot be combined with `play`):

```sh
# Tree-driven motions from tree.json beside layerset.json
./art plan '{"steps":[{"id":"splash","kind":"livesplash","layerset":"@RUN:scene/layerset.json","play":{"*":true}}]}' --save splash-tree
# Without a part tree: exact layer name -> wave, drift, glow or breathe
./art plan '{"steps":[{"id":"splash","kind":"livesplash","layerset":"@RUN:scene/layerset.json","motions":{"cloth":"wave","clouds":"drift","light":"glow","figure":"breathe"}}]}' --save splash-map
```

- **Tree pace (`play`):** maps part names (or `"*"` for all others) to loop length in seconds (negative reverses), `true` (default pace), or `false` (still). Parts unnamed by `tree.json` `seconds` or `play` stay still; parts sitting on a bending part move at its pace.
- **Uneven light (`lights`):** lamps, lit windows or glints that brighten and dim beside any motion, for example `[{"name":"lamp","at":[640,210],"reach":180,"range":[-0.08,0.1],"seconds":7}]` (`range` is the share of light lost and gained).
- **Setting out (`start` in a tree `motion` or a light):** a share of the loop from 0 to below 1, so that parts do not move in step; a tied part trails its driver by it. With `start` or `lights` the page begins as drawn and takes three seconds to come alive.
- **Pre-export checks:** hide each moving cutout first and confirm it is absent from the background and every other cutout; remove baked copies and complete revealed surfaces before exporting. If `drift` would expose a gap or backing outline, the exporter holds the edge and shortens interior drift.
- **Review:** keep the `splash/` folder intact and open `splash/index.html` directly from disk (no server). Inspect both motion extremes and `splash/review.json` (`still`, `shadows`, limited drift, baked `copies`, detached pieces).

## Editing `tree.json` by hand

Keep `tree.json` beside `layerset.json` with the stack's `tree` set to that filename. **After editing `tree.json`, remove `tree_sha256` from `layerset.json` or the set is refused.**

- Supported tree `motion` kinds: `turn`, `swing`, `hinge` (corners 1–2 of `plane`), `slide`, `bend`, `flow`, `scale_from` (use `scale_from` along a canvas edge to avoid opening a border gap). Provide `faces` for flat parts turning past edge-on.
- Add a `bend_groups` entry (`driver`, `members`, `pivot`, `zone`) even for a single bending part to prevent bright dots; each part supports one bend. `glow` works only via `motions` without a tree.
- A `rest_only` shadow hides on motion; for projecting shadows on turns, check `match` (`< 0.4` indicates a light or plane mismatch). Leave doors with painted light strips open if shutting would strand the light.

## Review

Open index.html directly from disk. Compare the still and check each moving part at its extremes for a second copy, a hole or scraps of other objects.

Run `./art describe livesplash --full` for fields, defaults, outputs and requirements.
