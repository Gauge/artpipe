# mapatlas

Pack registered sprite maps using one albedo trim and UV layout.

Read when: packing registered sprite map channels (albedo, tangent-space normal, depth, ORM, emissive) onto matching atlas pages on CPU.

## Usage

Supply equal-length lists of registered images (`albedo` required; optional `normal`, 8/16-bit grayscale `depth`, `orm`, `emissive`). Albedo alpha determines the trim crop (`trim_alpha`), with `extrude` repeating edge pixels before `padding`. Top-left UV bounds exclude border padding and `pivot` uses untrimmed coordinates.

```sh
./art plan '{"goal":"mapatlas","albedo":["input/albedo0.png"],"normal":["input/normal0.png"],"extrude":2,"padding":1}' --save sprite-maps
./art doctor --job sprite-maps
```

- Set `normal_y` (`up`/`down`), depth `encoding` (`linear`/`inverse`/`relative`) and `near` (`0`/`1`), and optional `pack` (e.g. `["orm.b","!orm.g","normal.r",1]`, 8-bit sources; `pack_space` declares `linear`/`srgb`).
- Writes `atlas.json`, `pages/` (RGBA normal pages keep source coverage or opaque alpha for RGB inputs) and `25d.json`.

## Review

Inspect every page for matching corners and edge bleed at the intended mip scale.

Run `./art describe mapatlas --full` for fields, defaults, outputs and requirements.
