---
audience: caller
covers: [tools/artpipe/workbench/printprep*.py, tools/artpipe/printprep_runtime.py, workflows/artpipe/setup/printprep.lock.json]
verified: unverified
---
# Prepare a model for 3D printing

Read when: checking and packaging printable geometry.

## Set up the geometry worker

`./art doctor --job NAME` checks the Python that will run each Print Prep geometry step. If its imports are missing, follow `setup_fix_cmd`. The step's `runnability` reason names the missing imports. `./art install --dry-run --job NAME` also reports the setup prerequisite.

- Linux x86-64 with glibc 2.27 or newer uses `./art setup --tools --stage printprep`.
- Windows x86-64 uses `.\art.cmd setup --tools --stage printprep`.

Setup installs a CPU-only Python environment under `packages/printprep` in the Artpipe home. The [wheel lock](../../workflows/artpipe/setup/printprep.lock.json) records each source, SHA-256 and license. `printprep` with `mode: "ranges"` uses the ordinary CLI and needs no geometry packages.

Use the same setup command to repair a damaged managed environment. Setup verifies the replacement before publishing it. If doctor reports an import check timeout, rerun doctor when the host is less busy.

If you manage your own Print Prep environment, set `ARTPIPE_PRINT_PYTHON` to its interpreter. Doctor checks the override first.

For optional crossing repair, set `crossing_python` to a separate Python with NumPy and [libigl's GPL CGAL bindings](../dev/3D-BUILDERS.md#print-and-deliver). You can also supply a repaired source mesh and omit `crossing_python`.

## Early geometry check

The `printprep` check samples walls and reports surface intersections. For a crossed shell, repair the source or use [optional crossing repair](../dev/3D-BUILDERS.md#print-and-deliver).

Solidify against printer settings and a surface error budget. Feed its bundle to later operations as needed. Size keys and drains for the actual printer and inspect the plate report before slicing.

Set `bed_mm` at export for your printer.
