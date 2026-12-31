---
audience: dev
covers: [tools/artpipe/capabilities/cutoutrig/]
verified: f4ca6e35a
---
# Block: cutoutrig (a flat figure stands and walks)
Read when: changing how a figure cut by partsplit is posed, how its joints are closed, or what counts as a walk

`figure.py` reads the parts and joints, `motion.py` poses them, and `check.py` measures the results. The code lives in the capability directory. Turns and large limb movements can expose seams or invent a shaped overlap. Check the animation as well as the still.

Use `./art describe cutoutrig --full` for the options and outputs.
