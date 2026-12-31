# modsprite

Export swappable sprite layers, socket previews and palette tables.

Read when: assembling swappable sprite parts on named sockets with palette tinting and look previews on CPU.

## Usage

Supply `images`, optional matching tint `masks` (both zero-indexed), `size: [w, h]`, `sockets` (`{id: [x, y]}`), back-to-front slot `order`, `items` (`{slot, socket, image, mask?, anchor?}`), optional `palettes` (1–3 `#rrggbb` hex colours per palette), and `looks` (`{items, palette?}`, at most one item per slot).

```sh
./art plan '{"goal":"modsprite","images":["input/body.png","input/arm.png"],"masks":["input/arm-mask.png"],"size":[256,256],"sockets":{"root":[100,150],"shoulder":[147,110]},"order":["body","sleeve"],"items":{"base":{"image":0,"slot":"body","socket":"root","anchor":[100,150]},"plain":{"image":1,"slot":"sleeve","socket":"shoulder","anchor":[147,110],"mask":0}},"palettes":{"blue":["#246fad"]},"looks":{"day":{"items":["base","plain"],"palette":"blue"}}}' --save modular-char
./art doctor --job modular-char
```

Grayscale masks tint colour 1; RGB masks blend up to 3 palette colours while keeping alpha and shading (`tint_light` in `character.json`). Writes `character.json`, `layers/`, `palettes/`, `previews/` and `25d.json`.

## Review

Check socket placement, layer order and palette bleed on each look.

Run `./art describe modsprite --full` for fields, defaults, outputs and requirements.
