# tpjson

Export TexturePacker JSON hash and array metadata from an atlas or animation record.

Read when: exporting TexturePacker JSON Hash and/or Array metadata from an atlas or animation record on CPU.

## Usage

Supply `input` (`atlas.json`, `flipbook.json`, `dirsprite.json`, `animexport.json` or `25d.json`), `layout` (`hash` default, `array`, or `both`), optional sibling `image` filename for `meta.image` (no directory separators, e.g. `atlas.webp`), and optional default animation `name`.

```sh
./art plan '{"goal":"tpjson","input":"input/atlas.json","layout":"both"}' --save export-tp
./art doctor --job export-tp
```

Writes `texturepacker.json` (plus `texturepacker-array.json` when `layout` is `both`) with `frames`, `rotated`, `trimmed`, `spriteSourceSize`, `sourceSize`, `pivot`, `meta` and `animations`. See [Web and engine formats](../../../../docs/artpipe/WEBFORMATS.md) for inline `texturepacker` flags on sheet steps.

## Review

Verify frame rectangles, trim offsets, rotation flags, pivots and animation sequences in a 2D loader.

Run `./art describe tpjson --full` for fields, defaults, outputs and requirements.
