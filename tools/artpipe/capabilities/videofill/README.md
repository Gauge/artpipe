# videofill

Fill moving video masks and extend the canvas with Wan VACE 1.3B.

Read when: erasing or replacing a tracked moving object, or outpainting a clip's edges (`pad: [left, top, right, bottom]`), using Wan 2.1 VACE 1.3B (Apache-2.0) and optional background reuse.

## Inputs and masks

Supply `input` (MP4, WebM, `frames.json` or up to 49 naturally sorted PNGs) and `mask_input` (one PNG, per-frame PNGs, or `@seg/tracks.json` from `segment` with `track: true`, selecting tracks via `part` or `parts` in matching frame order, size and fps):

```sh
./art plan '{"goal":"videofill","input":"$clip","mask_input":"$mask","reuse_background":true,"grow_shadow":true,"prompt":"The surrounding floor and its texture continue beneath the edit in even light.","seed":17}' --inputs '{"clip":"output/clip/frames.json","mask":"output/seg/tracks.json"}' --save erase-clip
./art doctor --job erase-clip
```

For removal, cover the object, its full shadow and reflection in one wide shape; a tight mask over a remaining shadow can make VACE regenerate the object. Pixels outside the grown mask stay exact in `@id/frames` (RGBA PNGs); `@id` (MP4) copies source audio packets.

## Engines, background reuse and checks

- **`engine: auto` (default) / `vace`:** reuses background where `reuse_background: true` finds ≥3 agreeing clean views on fixed shots (or registered views when `follow_camera: true`) and sends only unresolved pixels to VACE.
- **`engine: cpu`:** requires a mask and `reuse_background: true` without `pad`; runs without a graphics card or Wan weights and stops if any region still requires generation.
- **`engine: still`:** for fixed opaque removal with `reuse_background: true` (requires Klein and VACE installed); generates one still for the missing area and adjusts exposure per frame, falling back to VACE on visible joins, broken lines, camera motion, reflections or broad gradients (recorded under `still` in `fill.json`).
- **`grow_shadow: true`:** opt-in fixed-shot extension over a moving connected shadow using recorded floor pixels only (never sent to VACE; leave off if another dark object enters the shadow).

`retries` (0–4, default 1) retries dark holes, object remnants or broken background lines (`fail_on_dark_patch: true` errors instead of continuing). Inspect `fill.json` for border jumps, reversals, remnants and `shadow_growth_pixels`.

## Review

Play the clip at source speed and check the mask boundary, replacement continuity and padded edges. Look for things in the painted part that do not belong to the scene: the check sees only what changes over time.

Run `./art describe videofill --full` for fields, defaults, outputs and requirements.

## Known issues

- Up to 49 frames and 1024 px per output side; long shots need manual splits and matching across splits is not enforced.
- At work_side 384, filled regions can turn into blocks of wrong colour. Use 832 (or 512 on 8 GB cards when speed matters).
- Sharp textures, thin structures, moving shadows and fast motion can leave pale joins, soft patches, uneven lines, dark plates or ghost shadows.
- An invented object that stays still across the whole clip, or a brief faint line, can pass temporal checks.
- The MP4 is constant frame rate, flattened onto black, padded to even sides and omits HDR metadata.
