---
audience: caller
covers: [tools/artpipe/diorama*.py, tools/artpipe/spatial.py, tools/artpipe/depth_map.py]
verified: 4f35f1ff4
---
# diorama: one backdrop in 3D

Results vary from one input to the next. Look at each one before you use it.

Read when: cutting a flat backdrop into cards, relief or projection planes

Fields and defaults: `./art describe diorama`.

For an opaque painting, supply `masks` as registered foreground images ordered back to front. Alpha takes precedence over luminance when present. `threshold` defaults to 128. The tool adds the background, fills hidden pixels from visible samples on each card and checks both exposed edges of the lateral review. This option uses CPU fill and skips depth estimation. Inspect `scene.json` for coverage and per-layer fill counts.

Run `./art run workflows/artpipe/space-diorama.json` for a seeded example or supply a backdrop as `input`.
Set `fov` to the original vertical field of view in degrees (assumed 50 if unknown). Set `lit:true` for engine lighting.
Layers and relief accept `depth` as a path or `@step` (white near, optional `invert:true`). Omit it to run DA3 Base.
Check the depth guide for misplaced sky and silhouettes. `near` and `far` set camera distances in scene units.

- `./art make diorama '{"input":"input/view.png","depth":"input/z.png","mode":"layers","count":3}'` works offline.
  Cards run back to front. By default the cuts follow the edges in the depth map, so a rock or boat stays on one card, with its soft rim. That also holds for an object right at a cut or at the border of the picture. Masts, ropes and other thin parts that the depth map misses can still tear: look at the first and last preview frame. Set `cuts` to ascending thresholds such as `[0.25,0.7]` to choose them yourself.
  By default the colours beside a gap continue along the row (`fill:"cpu"`, no model). A wide gap beside a busy edge shows a soft patch. `fill:"inpaint"` lets SDXL paint over that fill (needs ComfyUI; without it the run stops before any work). `strength` (default 0.75) sets how far it may leave the fill: at 1 it paints from nothing and can add things that do not belong. `feather` blends repairs within the hidden region.
- `./art make diorama '{"input":"input/view.png","mode":"relief","max_triangles":8000,"split":0.2}'` cuts sharp depth jumps.
  A rear projection covers gaps. Use `solid:true` for narrow walls and a closed back, then feed `@scene` to a separate `meshprep` step.
- `./art make diorama '{"input":"input/view.png","mode":"projection","proxies":[{"type":"card","distance":9},{"type":"ground","y":-1,"near":3,"far":9}]}'`
  projects onto camera-space planes (+Y up, looking down −Z). Side walls use `x` instead of `y`. Card `rect` is normalized from top left.

`scene.glb`, `scene.json`, `layers/00.png` onward and any `depth.png` share the source framing. Blender renders `reference.png` from the original camera.
The `frames` directory and `preview.webp` show a lateral dolly, cropped by the fraction of near view width traveled. Use `preview:false` to skip Blender.
