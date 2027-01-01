---
audience: caller
covers: [tools/artpipe/workbench/part_edit*.py]
verified: unverified
---
# Edit a named part

Read when: changing one named mesh.

Use a [static GLB](3D-STATIC-INPUTS.md) and a named node. Split defaults to loose pieces. For a plane or cutter, give `by: "cut"` and its `spec`.

To split a closed `body` that spans Z = 0 to 4 mm in `source.glb`, save this as `cut.json`. The plane passes through `at` in millimetres, with Z up.

```json
{"cuts":[{"plane":{"at":[0,0,2],"normal":[0,0,1]}}]}
```

```sh
./art run '{"goal":"partedit","mode":"split","model":"source.glb","part":"body","by":"cut","spec":"cut.json","seed":17}'
```

Sealed cavities clear of the cut stay with their enclosing pieces. If a cut opens or crosses a sealed cavity, the edit stops and reports the cut number and cavity location in millimetres. Use that location to choose a cut that leaves the cavity sealed.

[Replace parts or materials](3D-EDIT-ORDERS.md) · [Split and fill](PARTS-3D.md) · [Verify retained surfaces](VERIFY-3D-EDIT.md)
