---
audience: caller
covers: [tools/artpipe/artifacts.py, tools/artpipe/multi_route.py]
verified: 4f35f1ff4
---
# Reuse outputs
Read when: feeding one step from another

For two results in one job, use a steps array. Name each step with `kind` and give it an id. Put
producers before consumers and refer to their outputs with @id. Use `goal` only for a single brief,
outside steps.
Here the transparent cutout stays available as its own result and also appears in the room.

```json
{"steps":[
  {"id":"sticker","kind":"cutout","input":"$subject"},
  {"id":"scene","kind":"compose","layers":["$room",{"image":"@sticker","at":[64,64]}]}
]}
```

Save this as a JSON file and run `./art plan JOB --inputs '{"subject":"input/subject.png","room":"input/room.png"}' --save NAME`. Substitute your file paths and a fresh saved name. Check `./art doctor --job NAME` before running.

| Reference | Selection |
| --- | --- |
| `@spark` or `@spark/primary` | Main result |
| `@spark/frames` or `@spark/frames/0000.png` | Frame directory or exact file |
| `@spark/sheet`, `@spark/atlas` | Named PNG sheet and atlas metadata |
| `@spark/=image` | Main result if its type matches, otherwise the sole image |
| `@RUN:spark/atlas` or `@RUN:spark/=atlas` | Named or typed result from the specified run ID |

Replace `RUN` with the run ID from the source manifest path. Use `./art status RUN --outputs` to find the real step IDs and output names.
Exact files and directories take precedence over aliases. Ambiguous types require a name.

An ordinary plan lists each step's `outputs` by name with `type` and step-relative `path`. An empty
primary path means the renderer supplies it. Status lists completed outputs, including dynamic files
such as extra pages. Checks that depend on unknown media still run during execution. Older runs can
supply names from their recorded file inventories. A cross-run reference verifies the selected bytes
and records the original run, step, kind, seed, type, digest and inherited models with the input.

After failure, use `./art status RUN` and `./art bundle RUN ID…` to stage successful deliverables.
`./art recover RUN --save retry1` pins the completed steps and plans unfinished work. Add `--again STEP --seed N` to redo a finished step with a new seed, along with the steps that use it.

When a linked layer image, layout image, part mask, lighting map, atlas page, view, training picture or caption index, frame sequence, tracked mask or local glTF resource changes, `./art recover` plans the affected steps and their dependents again. If the linked file is gone, or the document’s links were edited, it keeps finished results and says so. It warns when an older run lacks the file records. If you changed those files, rerun the original job. Keep linked files under their document’s folder.

For an interrupted or failed run, read any `before_recover` advice in status first. Run the command in `next` from the project root. If recovery succeeds, run `after_recover` from the same response. The two commands use the same save name, choosing another if `retry1` is taken.
Keep the source runs, including the manifests. A retry lets you bundle carried and newly finished steps together.

An earlier output may never have been reviewed, so `./art plan` lists `source_review` and `./art status` lists it per consuming step. Bundle and image reviews give `pass` or `fail` with the reviewer and any defects. An `./art saw` note gives `seen` with the agent’s words when there is no verdict. `measured only` gives the check counts, and `no record` covers imported files and steps with no checks. The calling agent decides whether to review a source first.

## More linked jobs

Replace the example text and file slots with your own. Each step remains available as a result.

### Cut out and make an icon

```json
{"steps":[
  {"id":"sticker","kind":"cutout","input":"$picture"},
  {"id":"icon","kind":"pixelicon","input":"@sticker","engine":"pixelize"}
]}
```

### Repair and enlarge a picture

```json
{"steps":[
  {"id":"fixed","kind":"repair","method":"mend","input":"$picture","mask":"$mask","prompt":"Restore the surface under the mark"},
  {"id":"larger","kind":"upscale","input":"@fixed","scale":2}
]}
```

### Repaint and cut out

```json
{"steps":[
  {"id":"paint","kind":"repaint","input":"$picture","element":"the vase","method":"surface","prompt":"Ochre glaze"},
  {"id":"sticker","kind":"cutout","input":"@paint"}
]}
```

### Make an atlas

```json
{"steps":[
  {"id":"spark","kind":"particles","effect":"burst","seed":17},
  {"id":"packed","kind":"atlaspack","input":"@spark/frames"}
]}
```
