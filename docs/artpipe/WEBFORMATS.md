---
audience: caller
covers: [tools/artpipe/webformats.py]
verified: eac92cad8
---
# Web and engine formats
Read when: exporting WebP, AVIF, KTX2, packed GLB or TexturePacker JSON

Request delivery formats explicitly; check `./art describe KIND` to see which inline options a step accepts. Replace example paths with your own project-relative files.

## TexturePacker JSON (`tpjson`)

Writes TexturePacker JSON Hash and/or Array metadata (`frames`, `rotated`, `trimmed`, `spriteSourceSize`, `sourceSize`, `pivot`, `meta`, `animations`, multi-page `related_multi_packs`). Rotated frames store unrotated trimmed `frame.w`/`frame.h` matching `spriteSourceSize` and occupy `(x, y, h, w)` rotated 90° clockwise.

- Standalone: `./art plan '{"goal":"tpjson","input":"input/atlas.json","layout":"both"}'` (accepts `atlas.json`, `flipbook.json`, `dirsprite.json`, `animexport.json` or `25d.json`; writes `texturepacker.json` and for `both` `texturepacker-array.json`).
- Inline (`atlas`, `atlaspack`, `animate`, `particles`, `dirsprite`, `flipbook`, `animexport`): `"texturepacker": "hash"|"array"|"both"` writes `*.tp.json` (and `*.tp-array.json`).

## KTX2 Basis Universal (`ktx2`)

Encodes images/atlases to Khronos KTX2 (`etc1s` via `basis-lz` or `uastc` with optional Zstd) using pinned KTX-Software (`packages/ktx/bin/ktx`, Apache-2.0) and runs `ktx validate`.

- Standalone: `./art plan '{"goal":"ktx2","input":"input/sheet.png","codec":"uastc","zstd":9,"mipmaps":true}'`.
- Inline (`texture`, `tile`, `normalmap`, `atlas`, `animate`, `particles`, `dirsprite`): `"ktx2": "etc1s"|"uastc"` writes `<stem>.ktx2` (`normalmap` sets `color_space: "linear"` and `--normal-mode`).
- Use `color_space: "srgb"` for colour, `"linear"` for normal/ORM/depth, and `premultiply_alpha: true` to avoid dark bilinear halos.

## Compressed glTF and exchange (`glbpack`)

Compresses self-contained `.glb` meshes via `gltfpack` (`packages/gltfpack/gltfpack`, MIT; `KHR_mesh_quantization`, optional `EXT_meshopt_compression` requiring `meshopt_decoder` in loaders) and checks with `glbcheck`.

- Standalone: `./art plan '{"goal":"glbpack","input":"input/prop.glb","compression":"meshopt","level":"high"}'` (`"compression": "none"` for quantization only).
- Inline (`mesh`, `meshprep`, `parallax`): `"glbpack": "quant"|"meshopt"` writes `<stem>.packed.glb`.
- Add `"exchange": ["usd","usdz","abc","fbx","stl"]` to export from the original GLB alongside `packed.glb` (`exchange.json`; Blender samples the first clip; keep `usd/` with textures; STL exports millimetres + `scale.json`). For VRM 1.0, use a prepared rest pose with the required joints in one connected skin. Supply the actual creator and approved metadata, for example `"exchange":["vrm"],"vrm":{"name":"Example","authors":["Creator"],"licenseUrl":"https://vrm.dev/licenses/1.0/"}`; `glbpack` keeps meshes, morphs and existing expressions/look-at/first-person data, drops clips/cameras, and infers no springs ([GLB checks](kinds/glbcheck.md#exchange-and-physical-dimensions)).

## Compressed audio (`audiopack`)

`audiopack` encodes mastered PCM WAV to `"formats": ["wav", "ogg", "opus"]` via FFmpeg (`libopus` 48 kHz for web; `libvorbis` for legacy engines), preserving loop metadata and verifying R128 loudness and true peak ([audio delivery](kinds/audiopack.md)).

## Web images (`webimage`)

Encodes lossless WebP (default, `exact=True` preserves RGB under alpha — bit-exact for RGBA sprites) and optional AVIF (YUV internally, better for large painterly/photographic textures).

- Standalone: `./art plan '{"goal":"webimage","input":"input/sheet.png","formats":["webp","avif"]}'` (writes `image.webp`, `image.avif`, `webimage.json`; `"lossless": false` for lossy WebP, `"avif_lossless": true` for 4:4:4 Q100 AVIF).
- Inline (`texture`, `tile`, `normalmap`, `atlas`, `animate`, `particles`, `dirsprite`): `"image_formats": ["webp"]` or `["webp", "avif"]`.
