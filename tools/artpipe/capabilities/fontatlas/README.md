# fontatlas

Pack Unicode glyphs with BMFont and web metrics.

Read when: packing Unicode glyphs from a TrueType or OpenType font into a bitmap or signed-distance-field atlas, or rendering one shaped directional text run.

## Setup and atlas modes

Install `msdf-atlas-gen` on Linux x86-64 with `./art setup --tools fontatlas` (requires CMake, a C++ compiler and FreeType/libpng development files). Supply a font you have rights to redistribute as an atlas and a literal `charset` (missing glyphs fail the step):

```sh
./art plan '{"goal":"fontatlas","input":"$font","charset":" AV0123","mode":"msdf","size":32,"seed":17}' --inputs '{"font":"input/font.ttf"}' --save ui-font
```

`bitmap` writes white glyphs with coverage in alpha; `msdf` and `mtsdf` write linear distance fields (`pxrange` defaults to 4). Ordinary atlas modes emit `atlas.png`, `atlas.json` (bottom-origin `msdf-atlas-gen` bounds) and bundle-eligible `atlas.fnt` (integer top-origin BMFont). Kerning reads `kern` or `GPOS` (GPOS fallback covers at most 256 non-space, non-combining, non-wide characters); complex scripts still need shaping.

## Shaped artwork mode

Set `artwork` (`direction` `ltr`/`rtl`/`ttb`, `language`, `features`, `color`, optional `fallback` fonts) in `bitmap` mode to render `charset` literally once via `hb-shape`, `hb-view` and `regex` (no `atlas.fnt`; `atlas.json` uses top-left pixels; canvas ≤32M pixels, `size` ≤4096, charset ≤4096 characters). Separate mixed directions before shaping.

## Review

Check baselines, pair spacing, accents and distance-field edges at display size.

Run `./art describe fontatlas --full` for fields, defaults, outputs and requirements.

## Known issues

- Sharing one baseline across fallback fonts can leave mismatched visual weights between faces; inspect joins across font changes.
