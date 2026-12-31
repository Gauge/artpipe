# External 2D rig test

Standalone CPU verification rig (Python 3.10+, NumPy, Pillow, ffmpeg with software H.264; no Artpipe dependency) that animates and relights exported PNG/JSON stacks or artist PSDs to expose gaps, halos and weak hidden paint.

```sh
python eval/rigtest/render.py /path/to/export/IMAGE_ID --output /path/to/rigtest/IMAGE_ID
python eval/rigtest/gallery.py /path/to/rigtest
python -m unittest discover -s eval/rigtest -v
```

Open `index.html` for contact sheets and clips (default 4 s, 24 fps, 640 px working edge, 2 encoder workers; override with `--seconds`, `--max-size 0`, repeated `--clip`). Keep third-party sources and outputs in local dev output directories.

- **Inputs:** `artpipe.flatlit/1` bundles (OpenGL normals, 16-bit camera-increasing depth), `layerset.json`/`parts.json` stacks, matting folders (`layers/`, `completed/`, `parts_export/parts.json`), or 8-bit RGB artist PSDs (Raw/PackBits; Normal/Multiply/Screen/Add) with `--rig-bindings` JSON (`artist_key: true`, per-layer `pivot`/`parent`/`role`/`motion`, optional `"order": "front to back"`). Gallery puts artist keys first with their `NOTICE.md`.
- **Layering-block evidence:** consumes part names/roles/hierarchy (`find`/`order`), straight-alpha edges + offsets (`edge`), hidden paint + completion masks (`fill`), Multiply shadow plates (`shadow`), and albedo/shading/highlight/normal/depth passes + `source.png`/`composite.png` (`light split`). Labels inferred parents, stand-in normals and legacy RGB completion proxies in the report.
- **Motion, light & review:** drives exported pivots/parents (stress clip tests ±42° limbs, ±21° head; parallax and strip sway for scenes), replays source light plus albedo-only, moving key, sunset and warm point light (`--no-depth-falloff` disables depth modulation), and overlays visible completion (magenta), internal joins (amber) and edge-colour outliers (cyan).

## External application checks

```sh
python eval/rigtest/godot.py /path/to/export/IMAGE_ID --output /path/to/local-comparison/IMAGE_ID --nested
```

- **Godot 4:** builds a temporary Movie Maker project from a flat-lit bundle (3 × 4 s clips; `--nested` for headless Gamescope, `--provisional` for changing bundles; native `CanvasTexture`, omitting separate shadow plates and depth falloff).
- **Inochi Creator:** import layered PSD via **File → Import → Photoshop Document**, save as a new `.inx` without altering the source PSD, and compare names, positions, draw order, visibility, Multiply shadows and Additive highlights.
