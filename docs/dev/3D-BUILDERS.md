---
audience: dev
covers: [tools/artpipe/workbench/*.py, tools/artpipe/workbench/inside/*.py]
verified: unverified
---
# 3D builder reference

Read when: authoring native orders or their input files.

[3D jobs](../artpipe/3D-JOBS.md) has caller orders. Native scripts are in `tools/artpipe/workbench`. Resolve paths relative to the order file. Keep the reference images and sidecars beside it.

## Coordinates and input files

- GLB stores metres with Y up. The workbench's modelling coordinates are millimetres with Z up and the front towards negative Y. Scope boxes, cut coordinates, mating frames and triangle witnesses use those workbench coordinates. A delivery close-up's `at` and `span_m` use GLB coordinates.
- Follow the [static GLB limits](../artpipe/3D-STATIC-INPUTS.md). Scene peel also requires opaque meshes and registered cameras.
- A `sheet_views.json` file has a `views` array with relative image paths, camera fields and a shared frame. Transparent images supply silhouettes. Keep the original photos and their registration. Generated evidence can guide an edit. Use independent measurements to verify fit.
- `sight.py solve` takes marked positions and writes `views.json`, an overlay and residuals. `join` combines view records. `meet` needs a pixel pair or `-` per view in file order and a common world frame. `profile` samples section edges along the supplied axis.
- `measure.py` works from the visible evidence and accepts a cutout and manual marks. `measurement_intake.py` records calibrated readings. Repeated counts, thin widths or near-circular features need corroboration when the outline is ambiguous.

## Build and finish

- For form schemas and evidence, see [forms](../artpipe/FORM.md) and [fitting](../artpipe/FORM-FIT.md).
- [Scripted builds](../artpipe/WORKBENCH-BUILD.md) use `closed.py` with `cad` or `blender`, a script, `--job` and optional `--inputs`. On Linux the closed area uses bubblewrap, with work under `/work` and read-only ingredients under `/in`. The Windows job object limits work without the Linux filesystem isolation. A build script can use `inside/partkit.py`, `inside/quads.py` or `inside/assemble.py` to write named meshes.
- Build123d scripts can use `inside/precision.py` for named solids, STEP, STLs and drawings. Give measured sections, bores, probes and tolerances. Use setup stage `cad` for the pinned environment.
- Run `python tools/artpipe/workbench/finish.py --help` for finish options. Material patterns are first-match. Low geometry supplies UVs. Bake writes colour, tangent normals and combined occlusion, roughness and metal. Check seams under stable cameras and lights. `preserve_geometry: true` skips simplification. Add `preserve_normals: true` to keep low-mesh shading.
- Photo continuation infers tone and grain only on existing surfaces. Coverage distinguishes sampled and continued texels. Light fitting uses recorded lights or estimates a shared lighting recipe. Artpipe's lights mode needs the optional Mitsuba environment and LLVM CPU backend.

### Scripted example with two mesh resolutions

Save this as `build_pair.py`. From the project root, run `WORKBENCH="$PWD/tools/artpipe/workbench" python build_pair.py` with the workbench Python. It writes `low.glb` and `high.glb` with the same part names. The back plate comes away along positive Y.

```python
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(os.environ["WORKBENCH"]) / "inside"))
import quads as q

for filename, steps in (("low.glb", 1), ("high.glb", 8)):
    parts = {
        "bay_shell": q.bay(64, 48, 20, 3, 8, axis=(0, 1, 0), steps=steps),
        "back_plate": q.block((64, 48, 4), (0, 22, 0), axis=(0, 1, 0)),
    }
    print(q.write(filename, parts))
```

## Split, fill and verify

- `separate.py propose` renders views and records votes and patch numbers on a named proposal sheet. The native default uses SAM 3 and the standard 16 views. Visible votes settle along existing triangle edges; nearby surfaces can inform unseen faces. Cut reads the same proposal and checks the source hash and names. Leave uncertain regions separate or resolve them explicitly. An output triangle index maps back to its source in `source_triangles.npz`.
- `complete.py propose` labels open rims. `fill` recomputes the rim plan. Use `without` for removed parts, `cut_out` for an explicit box or source triangle range and `widen_mm` for an additional strip at a removal. A hole override can request a smooth continuation, a flat fill, a bridge, a join, a copy, a placed piece, or an open rim. Copy and piece orders take a registered donor specification. Preserve known functional openings. The colour default continues the surroundings. Plain tone and picture-model colour are separate choices. `pictures` maps a hole number to an existing aligned image. Drawn or continued areas need review.
- `complete.json` records the fill's `crossings` check. A crossing fails the fill verdict and records a triangle witness on each surface. If verification cannot establish the crossing result, the verdict is `not checked`. In both cases the native command exits nonzero and retains the GLB, sheets and verification order. Zero detected crossings still leaves the draft's inferred shape and colour for review.
- A verification order has `version: 1`, `before`, `after`, `parts` and `regions`. Every active mesh is mapped exactly once on each side. A part row has `id` and lists of `before` and `after` node names. A region names its part and gives a world box or ranges of source or target triangles, then declares which of `shape` and `colour` can change. Source ranges use `before_triangles`, target ranges use `triangles`. Each range gives `node`, `first` and `count`, starting at zero within the node's primitive order. Supply provenance with `seen`, `inferred` or `generated`. A provenance tag alone grants no change.
- Verification compares oriented triangles rounded to 0.000001 mm and their base-colour bindings. Matching can tolerate a supplied `position_tolerance_mm`. A retessellation can fail even with a similar surface. An unresolved protected texture payload remains unchecked. Inspect the location and the channel of the first disagreement.
- A reversible join archive records source and joined hashes plus ownership material tags. Restore verifies the archive bytes. Recover needs one retained material identity per ownership tag. Separation uses a joint frame or supported pin and bore witness. A static fit supplies no path test. Use an ordered disassembly plan to test moving bodies through their travel.
- Scene peel face marks take an object name and ranges with `node`, `first` and `count`.

## Print and deliver

- Print settings give FFF or resin technology, wall, detail and layer sizes, overhang angle, and nozzle or drain size as applicable. Print bundles store millimetre meshes and settings. Split and hollow write new bundles. Export checks surfaces and positions pieces on plates.
- Crossing repair with libigl/CGAL is optional. Use a separate Python environment and pass its executable as `crossing_python` in solidify. Use the corresponding package licence and pin for that environment. The default uses the ordinary bounded repair path.
- Delivery uses portable Blender. Reduce prioritizes boundaries and sharp edges. The UV plan must match the bake target. Bake reports projection misses and unresolved texels. Qualify compares silhouette and colour at matched cameras.
