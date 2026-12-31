---
audience: caller
covers: [tools/artpipe/webformats.py]
verified: 4f35f1ff4
---
# Web and engine formats
Read when: exporting WebP, AVIF, KTX2, packed GLB or TexturePacker JSON

Request a delivery format explicitly. Use `./art describe KIND` to check whether a step writes it directly.

Replace the example paths with your own project-relative files.

## TexturePacker JSON (`tpjson`)

Emits de facto TexturePacker **JSON Hash** and/or **JSON Array** metadata (`frames`, `rotated`, `trimmed`, `spriteSourceSize`, `sourceSize`, `pivot`, `meta`, `animations`, and multi-page `related_multi_packs`) readable by PixiJS, Phaser, and other 2D loaders.

- Standalone plugin: `./art plan '{"goal":"tpjson","input":"input/atlas.json","layout":"both"}'` (accepts `atlas.json`, `flipbook.json`, `dirsprite.json`, `animexport.json`, or `25d.json`; emits `texturepacker.json` and, for `both`, `texturepacker-array.json`).
- Inline option on `atlas`, `atlaspack`, `animate`, `particles`, `dirsprite`, `flipbook`, and `animexport`: set `"texturepacker": "hash" | "array" | "both"` to write `*.tp.json` beside the default JSON, and for `both` also `*.tp-array.json`.
- Rotated frames store unrotated trimmed `frame.w`/`frame.h` matching `spriteSourceSize` and occupy `(x, y, h, w)` rotated 90° clockwise on the sheet.

## KTX2 Basis Universal (`ktx2`)

Encodes textures and sprite atlases into Khronos **KTX2** with Basis Universal (**ETC1S** via `basis-lz` or **UASTC** with optional Zstd supercompression) using pinned KTX-Software (`packages/ktx/bin/ktx`, Apache-2.0).

- Standalone plugin: `./art plan '{"goal":"ktx2","input":"input/sheet.png","codec":"uastc","zstd":9,"mipmaps":true}'` (validates output with `ktx validate` and KTX2 header checks).
- Inline option on `texture`, `tile`, `normalmap`, `atlas`, `animate`, `particles`, and `dirsprite`: set `"ktx2": "etc1s" | "uastc"` to emit `<stem>.ktx2` beside the PNG (`normalmap` automatically sets `color_space="linear"` and `--normal-mode`).
- Use `color_space: "srgb"` for color/albedo and `"linear"` for normal/ORM/depth maps; `premultiply_alpha: true` avoids dark edge halos under bilinear filtering.

## Compressed glTF and exchange formats (`glbpack`)

Optimizes and compresses self-contained `.glb` meshes with **meshoptimizer `gltfpack`** (`packages/gltfpack/gltfpack`, MIT, standalone binary, no Node.js), applying `KHR_mesh_quantization` and optional `EXT_meshopt_compression`, then validates with `glbcheck`.

- Standalone plugin: `./art plan '{"goal":"glbpack","input":"input/prop.glb","compression":"meshopt","level":"high"}'` (or `"compression": "none"` for quantization-only `KHR_mesh_quantization`).
- Inline option on `mesh`, `meshprep`, and `parallax`: set `"glbpack": "quant" | "meshopt"` to emit `<stem>.packed.glb` next to the uncompressed GLB.
- Avoids external fallback `.bin` buffers so every `.glb` remains self-contained; loaders using `meshopt` must enable a `meshopt_decoder`.

To export from the original GLB alongside `packed.glb`, add `"exchange":["usd","usdz","abc","fbx","stl"]` or a subset. Check the reopened files in `exchange.json`. Blender samples the first clip. Keep the `usd/` folder and textures together. STL saves the first pose in millimetres with `scale.json` and wall, boundary and shell measurements.

For VRM 1.0 use a prepared rest pose with the required joints in one connected skin. Supply the actual creator and approved metadata, for example `"exchange":["vrm"],"vrm":{"name":"Example","authors":["Creator"],"licenseUrl":"https://vrm.dev/licenses/1.0/"}`. The `glbpack` exporter retains mesh and morph data, drops clips and cameras, keeps the expressions, look-at and first-person data the GLB already records, and infers no expressions, gaze or springs. See [GLB checks](kinds/glbcheck.md#exchange-and-physical-dimensions).

## Compressed Audio (Opus and Ogg Vorbis)

Delivered by `audiopack` (FFmpeg `libopus` at 48 kHz and `libvorbis` alongside mastered PCM WAV, preserving `smpl` and `LOOPSTART`/`LOOPLENGTH` loop metadata and verifying decoded R128 loudness and true peak).

- Use `audiopack` with `"formats": ["wav", "ogg", "opus"]` (or any subset) for [audio delivery](kinds/audiopack.md) from the original WAV.
- Opus targets low bitrate and low decode overhead for web/browser playback; Ogg Vorbis covers legacy engines without Opus decoders.

## Web Images: Lossless WebP and Optional AVIF (`webimage`)

Encodes textures and sprite sheets to **lossless WebP** (default, with `exact=True` to preserve RGB under alpha) and optional **AVIF** via Pillow.

- Standalone plugin: `./art plan '{"goal":"webimage","input":"input/sheet.png","formats":["webp","avif"]}'` (writes `image.webp` and/or `image.avif` plus `webimage.json`; use `"lossless": false` for lossy WebP or `"avif_lossless": true` for 4:4:4 Q100 AVIF).
- Inline option on `texture`, `tile`, `normalmap`, `atlas`, `animate`, `particles`, and `dirsprite`: set `"image_formats": ["webp"]` or `["webp", "avif"]` to write lossless `.webp` and/or lossy `.avif` next to the PNG.
- Lossless WebP is bit-exact for RGBA sprites and atlases; AVIF uses YUV internally (small chroma rounding error even at quality 100) and suits larger photographic or painterly textures.
