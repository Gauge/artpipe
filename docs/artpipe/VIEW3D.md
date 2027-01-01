---
audience: caller
covers: [tools/artpipe/viewer3d*.py, tools/artpipe/viewer_ui/, tools/dev/review_ui/three/]
verified: 94d81688e
---
# View 3D models
Read when: you want a browser link to inspect a finished model.

Run `./art next RUN/STEP` and follow the `next` command. You can also run `./art view3d RUN/STEP` directly or pass one or more GLB, OBJ, STL or PLY files to `./art view3d`. Open the returned `url` in a browser on the same computer. The reply also includes a short `say` message to share with the person opening it. `./art view3d --sample suite` returns a link to four synthetic examples, including an animated model and a registered reference.

## In the viewer

- Turn, pan and zoom with a mouse, touch or the canvas keyboard controls. Choose a fixed view, reset the camera, or turn on Auto-turn. Show, hide, highlight, isolate or pull apart named parts.
- Choose a surface display, adjust the light or ground shadow, and inspect the model facts. Use Measure distance to pick two surface points. GLB uses metres and OBJ, STL and PLY use the coordinates in the file. Enable Show section to slide a cut through the model.
- Switch models or compare two at the same camera and scale. Reference pictures recorded by the run appear beside the model. Use `--reference IMAGE` to add a picture or `--views VIEWS.JSON` to supply views with known cameras. Select Match camera before setting Photo overlay. For a GLB with an animation, open Animation to play, pause or rewind it.
- Save picture downloads the current view as a PNG. Copy link includes the selected model, camera, surface display, hidden parts and amount pulled apart.

If the browser loses its graphics context, the viewer displays a recovery message and keeps the active model and controls. When graphics return, the viewer resumes the same view. Reload viewer reopens the link with its saved settings.

## Files and access

Use a self-contained GLB for textures and animation. OBJ opens with geometry and any vertex colors in the file. Its separate material and texture files are outside the selection. STL and PLY support ASCII and binary files.

The viewer listens on loopback, serves only the chosen models and pictures plus the viewer itself, and leaves source files untouched. It uses local libraries and stays available after the calling terminal closes. `./art view3d --stop` stops the viewer. Starting it again keeps the same link for a registered selection when its port is available. If the port is occupied, run the same viewing command and use the replacement `url` in its reply. `previous_url` identifies the address that changed.
