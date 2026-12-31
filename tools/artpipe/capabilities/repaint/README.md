# repaint

Generate anew inside a mask, box or named element, or extend past the edges with pad, keeping all unmasked pixels and source alpha byte-identical. Bench: FAIL on SDXL by one check (extend_seam), FAIL on Klein.

Read when: repainting a selected region or extending a canvas while keeping untouched pixels and source alpha byte-identical. Start with the [repaint guide](../../../../docs/artpipe/kinds/repaint.md) and [method selection](../../../../docs/artpipe/kinds/repair.md#name-the-method).

## Selection and methods

Supply `input`, `prompt` and exactly one selection mode: `mask` (source-sized grayscale), `box` (`[x0, y0, x1, y1]` pixels), `element` (named part via SAM 3, or `foreground`), or `pad` (`[left, top, right, bottom]` added pixels). Everything under the mask is regenerated, people included. Check `mask.png` on named selections for background visible through openings, and add a source-sized grayscale `protect` PNG (white preserves, black leaves editable).

```sh
./art plan '{"goal":"repaint","input":"input/table.png","mask":"input/cup-mask.png","method":"fill","prompt":"A blue ceramic cup on the wooden table","seed":17}' --save cup-fill
./art doctor --job cup-fill
```

Set `method` explicitly on masked edits (`paint`, `fill`, `mend`, `surface` or `reshape`); omitting it without a non-Klein `engine` or paint-only option stops planning to ask. For removing an object, use `edit` with `operation: "remove"`, `keep_unchanged: true` and `remove_target`, `element` or `box`.

- **`paint`:** generates inside the mask over existing pixels. Without `engine`, inherits the source picture's checkpoint, LoRAs, sampler, `cfg` and prompt.
- **`fill`:** replaces the masked area (keeps known source model, else Klein). Masked SDXL `fill` uses surrounding colours and a differential noise mask; pass an inspected source-sized `fill_draft` with `strength` to guide it.
- **`mend`:** repairs stains or flaws on Klein; use `fault_box` or `fault_mask` inside a wider context box for small specks.
- **`surface` / `reshape`:** `surface` changes material keeping shape; `reshape` allows a new outline on opaque pictures (cut out afterwards; check `paste.json` and try another seed if extra pieces appear).

## Extension, engines and checks

`pad` defaults to ~20% inward `overlap` (capped at 256 px) with `seam_cut: true`; set `overlap: 0` to keep all source pixels untouched at higher join risk, or `two_pass: true` on native engines for a detail pass. Extending flat or pixel art can soften colours or break the pixel grid. Crop a pale paper border first, or use `method: "fill"` with `overlap` covering the border plus `feather`.

Defaults leave `sdxl` and `anime` inpaint at `differential: 32`, `strength: 1.0`, and `klein` at `latent_mask: true`, `differential: 32`, `source_reference: false`. Optional SDXL helpers (`inpaint_model`, `inpaint_controlnet`) are never auto-enabled; install with `./art install --component sdxl-inpaint` or `./art install --component xinsir-union-promax`. Note: `anime` is non-commercial, non-production only; `zimage` does not support extend. Unsupported engine/input pairs fail at plan time.

Inspect `retouched.png` and `paste.json` (`paste_check`, `extend_check`). Treat `check_paste` as evidence, not proof; DINOv3 cosine is informational only. Name desired colours in `prompt` or list exact hex shades in `intended_colours` (`colour_mode: "lock"` snaps them).

## Review

Verify seamless mask boundaries, matching style/lighting/grain, zero backdrop patches or detached islands in paste.json, and byte-identical unmasked pixels and alpha.

Run `./art describe repaint --full` for fields, defaults, outputs and requirements.

## Known issues

- alpha and loop pass their SDXL bench (50 of 52 cases on the first seed, 52 of 52 within four), but its checks miss visible faults. Look at every result.
- loop can mirror shapes beside the join, and line art can keep a thin pale line there.
- alpha=extend can paint a plain block instead of feet under a flat vector figure, turn foliage brownish purple, and leave faint specks above a strip.
