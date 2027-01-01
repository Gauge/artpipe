# Way B: exact construction
You write short scripts that build every part exactly, run them in the closed work area, measure the result against the pictures and correct it. Do not generate shapes with an image or mesh model.

Below, `PY` is `{home}/comfyui/.venv/bin/python` and `W` is `{program}/tools/artpipe/workbench`.

## The loop
1. Measure the pictures. `given/views/views.json` gives each camera: `scale` in pixels per metre and `centre`, the middle of the picture in metres along its right and up. All pictures share one scale.
2. Write down a table first: every part with its size and place, every axis and pivot, in millimetres. All scripts read their numbers from this one table, so that a change is one number.
3. Write the script in `work/build/` and run it:
   `PY W/closed.py cad work/build/make.py --job work/build --inputs given`
   `cad` has build123d, bd_warehouse (screws, bearings, threads) and py_gearworks (gears). `blender` in its place runs the script in Blender without a window: use it for cloth, soft and grown shapes.
   The script sees its folder as `/work` and `given/` as `/in`. It has no network and cannot write anywhere else. The answer is short JSON: the files made, or the error with its line.
4. Put the parts together with the helper `assemble`, which both kinds of script can import. It takes millimetres with Z up and the front towards -Y, and writes the GLB as the task wants it, movement included:
```python
import assemble as a
from build123d import *
body = Box(80, 40, 60) - Cylinder(8, 60)
poses = [{"wheel": a.turn(axis=(0, -1, 0), at=(10, 0, 50), degrees=6 * i)} for i in range(61)]
a.write("model.glb", {"body": a.part(body, "#556070", metal=.8, rough=.4), "wheel": a.part(wheel, "#c09040")}, poses)
```
   `a.move(x, y, z)` slides, `@` joins two steps (the right one comes first), `a.four_bar(crank_pivot, crank_pin, rocker_pin, rocker_pivot, degrees)` gives the three angles of a linkage.
5. Measure: `PY W/match.py work/build/model.glb given/views/views.json --parts given/parts.json`
   It names for every direction how far the outline is off in percent of the height, where, and which part is nearest, then missing parts, clashes, loose parts. Work on the worst direction first. Repeat until all are well below 3 %.
6. Look into the holes: an opening the pictures show must go right through.

## Good to know
- Build each part from its own sketch, not from many boxes. Round and bevel edges as the pictures show: sharp edges look wrong from close up.
- Cloth: build the surface with folds in Blender, give it thickness, and keep it clear of what lies below and above.
- Leave 0.2 to 0.4 mm between things that move past each other.
- Make `changed.glb` from the same table with the changed number, and put the given part in with `a.part("/in/swap.glb", colour)`. A GLB keeps its place.
- One script may take 5 minutes and 4 GB. More: `--seconds`, `--memory`.
