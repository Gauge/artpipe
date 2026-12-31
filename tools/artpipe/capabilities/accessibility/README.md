# accessibility

Check shaped label fit, glyph coverage, contrast, color vision and timed subtitle speed.

Read when: checking text label fit, glyph coverage, contrast, colour-vision legibility and timed subtitle speed.

## Usage

Supply nonempty `labels`, timed `captions` (such as `@edit/cues.json`, required for `max_cps`) or both, with `#rrggbb` `foreground` and `background` colours. Run `./art run workflows/artpipe/accessibility.json` for a bundled example, or plan directly:

```sh
./art plan '{"goal":"accessibility","labels":["Continue","Audio settings"],"width":208,"height":50,"expand_pct":35,"foreground":"#ffd787","background":"#17253a","seed":17}' --save label-check
```

Choose one installed Fontconfig `font` per step (requires `fc-match`). Fallback fonts fill missing characters; `missing` counts glyphs the chosen face lacks, while `not_drawn` counts glyphs no installed font provides (shown as `[U+...]` in `preview.png`). `direction: "auto"` follows the first strong character; `wrap` breaks at spaces and between Chinese, Japanese and Korean characters.

## Preview, limits and caveats

`preview.png` shows original and expanded labels clipped to `width` and `height` across normal vision plus full-severity protan, deutan and tritan simulations. Contrast uses solid standard red-green-blue (sRGB) colours; `cps` counts grapheme clusters including spaces per cue second.

Warnings flag overflow and contrast below Web Content Accessibility Guidelines (WCAG) AA, but only explicit limits (`max_missing`, `max_overflow`, `min_contrast`, `max_cps`) gate the step. Shaping faults can go unseen and the target renderer may select different fonts.

## Review

Inspect the resolved font, bidi order, breaks, clipped text, simulated colors and timing in context.

Run `./art describe accessibility --full` for fields, defaults, outputs and requirements.
