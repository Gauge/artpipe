# accessibility

Check shaped label fit, glyph coverage, contrast, color vision and timed subtitle speed.

Run `./art run workflows/artpipe/accessibility.json`. Supply labels or Artpipe captions such as `@edit/cues.json`. Each label must be a nonempty string, foreground and background must be `#rrggbb`, and `max_cps` requires `captions`.
Choose one installed Fontconfig face per step. Other fonts, from `packages/fonts` or this machine, fill in for characters it lacks. Emoji are drawn in one colour. Pillow with RAQM shapes the result. Auto direction takes the first strong character.
Wrap breaks at spaces and between CJK characters with basic punctuation protection. Control and variation selectors are skipped for cmap coverage.
`missing` counts distinct characters the chosen face lacks. `not_drawn` counts those no font here has; the preview shows their codes, such as [U+16F00]. Both are named per label and in a warning. Shaping faults can go unseen, and the target renderer may choose other fonts.
Chinese, Japanese and Korean share codes. Kana selects Japanese; otherwise Hangul selects Korean, Han text selects Chinese, and other text leaves the language unset.
Preview rows show original and, when requested, expanded labels clipped to width and height. Overflow counts labels failing either layout.
Columns show normal vision then protan, deutan and tritan simulations at full severity using [Machado et al.](https://lume.ufrgs.br/bitstream/handle/10183/27630/000751721.pdf).
[Contrast](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) uses specified solid sRGB colors. CPS counts grapheme clusters including spaces per cue second.
A warning names labels that do not fit and contrast below WCAG AA. Only explicit limits gate. Review with readers and compare with the target renderer.

## Example brief

```json
{"goal": "accessibility", "labels": ["Continue", "Audio settings"], "width": 208, "height": 50, "expand_pct": 35, "foreground": "#ffd787", "background": "#17253a"}
```

## Options

See `./art describe accessibility --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `captions` | `cues` | Optional |  |
| `labels` | `list` | `[]` | Strings in display order. Timed cue texts are appended. |
| `font` | `str` | `"sans-serif"` | Installed Fontconfig pattern, e.g. sans-serif:lang=ja. Check resolved family in report. |
| `size` | `int` · at least 1 | `24` |  |
| `direction` | `str` · `"auto"`, `"ltr"`, `"rtl"` | `"auto"` |  |
| `width` | `int` · at least 1 | `320` |  |
| `height` | `int` · at least 1 | `64` |  |
| `wrap` | `bool` | `false` |  |
| `expand_pct` | `num` · at least 0 | `0` | Stress layout by repeating a prefix to add this percentage of graphemes. |
| `foreground` | `str` | `"#ffffff"` |  |
| `background` | `str` | `"#000000"` |  |
| `max_missing` | `int` · at least 0 | `null` |  |
| `max_overflow` | `int` · at least 0 | `null` |  |
| `min_contrast` | `num` · 1 to 21 | `null` |  |
| `max_cps` | `num` · at least 0 | `null` |  |

## Outputs

Primary file `accessibility.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `accessibility.json` | `accessibility` | Yes |
| `preview.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `missing` | <= `max_missing` |
| `overflow` | <= `max_overflow` |
| `contrast` | >= `min_contrast` |
| `cps` | <= `max_cps` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `regex` |
| Commands | `fc-match` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect the resolved font, bidi order, breaks, clipped text, simulated colors and timing in context.

Use `./art describe accessibility --full` for integrity overrides.

## Results

- 4/4 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/accessibility/showcase.json`).
