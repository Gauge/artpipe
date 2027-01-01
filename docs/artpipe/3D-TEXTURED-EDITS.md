---
audience: caller
covers: [tools/artpipe/workbench/part_edit.py, tools/artpipe/workbench/photograph.py, tools/artpipe/workbench/delivery.py, tools/artpipe/workbench_jobs.py]
verified: unverified
---
# Check textured edits

Read when: changing or comparing the finish on a textured 3D model.

For a local finish change, give `partedit` in `material` mode a mesh node and a JSON `spec` with `region.box_mm` and `material`. The box has lower and upper corners in world millimetres, Z up. Every corner of an edited triangle must fit inside the box. Give one or more of `baseColorFactor`, `metallicFactor` and `roughnessFactor`. The selected triangles keep their original maps, UVs and geometry. Use the changed and unchanged triangle counts to check the selection.

For matching views, give `finish3d` in `render` mode the same `views` file for each GLB. A camera can have `name`, `size`, `yaw`, `pitch`, `centre` and `scale` with no reference picture. `centre` is in metres in the camera plane and `scale` is in pixels per metre. Include angled and reverse views for texture seams. Add `image` to a camera to compare a registered photograph.

A bounds-fitted replacement needs inspection at the joint. `check3d` in `contact` mode checks sampled connectivity, including overlaps. Use clearance evidence to check moving parts.

`delivery3d` in `reduce` mode carries the authored glTF materials and embedded map bytes into the lighter mesh. Use `qualify` to compare appearance at the intended distances.
