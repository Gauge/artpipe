---
audience: caller
covers: [tools/artpipe/voxstack*.py]
verified: 573d3c586
---
# voxstack: stacked slices and voxels
Read when: slicing a model for sprite stacking

Give a self-contained binary glTF (`.glb`) for Blender voxelization or a MagicaVoxel `.vox` for processor slicing.

```sh
./art make voxstack '{"input":"input/prop.glb","size":32,"slices":16,"pitch":1,"colors":16,"export_vox":true}'
```

Check `strip.png`, `slices/` and the rotated previews. `stack.json` records the pivot, slice count and `pitch` (vertical pixels per slice). `fit: "cubic"` keeps equal voxel scale across axes. Interior filling applies to closed geometry. Use `palette` or `colors` for one shared palette and `outline` for a per-slice edge. Inspect the silhouette at playback scale.

`export_vox: true` writes `model.vox`, with at most 256 voxels per axis and 255 colours. Use `./art describe voxstack --full` for ranges, shading and preview controls or run `workflows/artpipe/voxstack.json` with `./art run`.
