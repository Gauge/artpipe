---
audience: caller
covers: [tools/artpipe/workbench/closed.py, tools/artpipe/workbench/inside/assemble.py, tools/artpipe/workbench/inside/partkit.py, tools/artpipe/workbench/inside/quads.py]
verified: unverified
---
# Run a scripted 3D build

Read when: running a CAD or Blender script.

Use `build3d` with `mode: "script"`, a `script` path and `engine: "cad"` or `"blender"`. Pass an ingredient directory in `inputs` if the script needs source files. Check dependencies with `./art install --dry-run --job NAME`. See the [CAD setup instructions](PRECISION-SOLIDS.md) for the CAD environment. On Linux, the script writes deliverables under `/work` and reads ingredients under `/in`. The result collects files from the work area.

[Sandbox and precision exports](../dev/3D-BUILDERS.md#build-and-finish) · [CAD texture rights](CAD-TEXTURES.md)
