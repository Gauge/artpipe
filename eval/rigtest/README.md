# External 2D rig test

This development rig reads exported PNG and JSON files using Python 3.10+, NumPy, Pillow and ffmpeg with a software H.264 encoder. It runs on CPU and has no Artpipe dependency.

```sh
python eval/rigtest/render.py /path/to/export/IMAGE_ID --output /path/to/rigtest/IMAGE_ID
python eval/rigtest/gallery.py /path/to/rigtest
python -m unittest discover -s eval/rigtest -v
```

Open the output's `index.html` for the lighting comparisons, videos and contact sheets. Clips default to four seconds at 24 fps and a 640-pixel working edge. `--seconds 6` extends the loop, `--max-size 0` uses the native canvas, and repeated `--clip` options select individual clips. The encoder uses two workers by default.

- **Inputs** include `artpipe.flatlit/1` bundles, plain `layerset.json` or `parts.json` stacks, and matting examples with `layers/`, `completed/` and `parts_export/parts.json`. Relative pass filenames come from the manifest or the standard `NAME.PASS.png` names. The flat-lit loader reads OpenGL normals and 16-bit depth, where larger values are nearer.
- **Artist reference** inputs can be RGB 8-bit PSDs with flat paint layers, Raw or PackBits encoding and Normal, Multiply, Screen or Add blends. Pass a local `--rig-bindings` JSON with `artist_key: true` and a `layers` object keyed by PSD layer name. Each entry can give a canvas-space `pivot`, `parent`, `role` and `motion`. Use `"order": "front to back"` if the PSD records need reversing. The gallery places artist keys first and repeats their adjacent `NOTICE.md` attribution. These diagnostic overlays highlight authored pixels that were occluded at rest.
- **Motion** uses the exported pivots and parent links. For coarse stacks without a hierarchy, the rig attaches named limbs to the figure, hands to arms, and hair to the head when available. Scene motion uses depth-based parallax and a strip mesh for sway. The stress clip tests both sides of the requested move envelopes and reaches ±42° at limbs and ±21° at the head. Clips are selected according to the available parts.
- **Light** includes a source-pass replay, albedo-only view, moving key, sunset and warm point light. Fresh lighting uses linear-light Lambert shading, ambient and a small rim and specular term. It shifts any supplied cast-shadow plates relative to their source direction. `--no-depth-falloff` disables distance modulation from the depth pass. Legacy RGB retains its baked light and uses luminance and silhouette normals as a stand-in.
- **Review** compares rest RGB against the source and exported composite, samples canvas coverage, and links findings for find, edge, order, shadow, fill and light split to frames. The stress overlay marks visible completion in magenta, contrasting internal joins in amber and edge-colour outliers in cyan. The latter two are candidate regions for review. Older stacks use changed RGB or expanded alpha as a completion proxy. An albedo-only PNG and a side-by-side source versus moving-key clip isolate the lighting response.

Keep third-party sources and rendered results in local development output directories.

## Inputs from the layering blocks

| Block | Evidence the rig consumes |
| --- | --- |
| Find | Stable part names, roles, instance groups and the visible parts from `layerset.json` or `parts.json`. Distinct hands, arms, head and hair allow separate movement. |
| Edge | Pixel-aligned straight-alpha sRGB paint and an 8-bit coverage mask. Cropped legacy parts need their canvas offsets. Edge-colour candidates are useful for review alongside the rendered frames. |
| Order and pivots | A back-to-front draw order, canvas-space pivot hints and explicit parent names. A character may keep one root for coherent camera travel while independent scene elements use their own depth. |
| Fill | Completed paint behind occluders and, when available, a per-layer completion mask. The rig needs enough authored or generated overlap for the intended move envelope. |
| Shadow | A Multiply plate, the caster name, draw position and source-light direction. Shadow plates stay separate from opaque coverage. |
| Light split | Albedo, Multiply shading, Additive highlights, OpenGL normals, 16-bit linear depth, and the source-light metadata. `source.png` and `composite.png` give the rig two references for identifying source-pass and recomposition errors. |

Painterly, photographic and cel-style inputs can use the same PNG and JSON contract. The rig uses artist or export data directly when supplied and labels stand-in normals, inferred parents and the older RGB-based completion check in its report.

## External application checks

```sh
python eval/rigtest/godot.py /path/to/export/IMAGE_ID --output /path/to/local-comparison/IMAGE_ID --nested
```

- The generator makes a temporary Godot 4 project from a flat-lit bundle and records three four-second clips with Movie Maker. Use `--nested` for the headless Gamescope display and `--provisional` while the bundle may change. The two renderers share sprites, normals, lighting paths and joint poses. Godot uses its native CanvasTexture shader. Both comparisons omit separate shadow plates and depth falloff. [Movie Maker](https://docs.godotengine.org/en/stable/tutorials/animation/creating_movies.html) · [CanvasTexture](https://docs.godotengine.org/en/stable/classes/class_canvastexture.html)
- Inochi Creator imports artwork through **File → Import → Photoshop Document**. Test the layered export and the authored key, keep the folder structure, and save each as a new `.inx` file. Compare paint names, position, draw order, visibility, Multiply shadows and Additive highlights with the export. PSD blend and hierarchy import can vary; keep the source PSDs unchanged. [Creator’s Aka tutorial](https://github.com/Inochi2D/inochi2d-docs/blob/main/docs/source/creator/first-model/tutorial01.rst) · [PSD import notes](https://github.com/Inochi2D/inochi2d/wiki/Frequently-Asked-Questions)
