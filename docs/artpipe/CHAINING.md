---
audience: caller
covers: [tools/artpipe/artifacts.py, tools/artpipe/multi_route.py]
verified: 7752c897f
---
# Reuse outputs
Read when: feeding one job step from another or reusing saved results

Put each producer before its consumer in `steps`. Name each step with `kind` and give it a unique `id`. Use `goal` for a brief outside `steps`.

```json
{"steps":[
  {"id":"sticker","kind":"cutout","input":"$subject"},
  {"id":"scene","kind":"compose","layers":["$room",{"image":"@sticker","at":[64,64]}]}
]}
```

Save the example as a job file and bind the slots with your project-relative paths.

```sh
./art plan JOB --inputs '{"subject":"input/subject.png","room":"input/room.png"}' --save NAME
./art doctor --job NAME
```

| Selector | Result |
| --- | --- |
| `@spark` or `@spark/primary` | Main output |
| `@spark/frames` or `@spark/frames/0000.png` | Directory or exact file |
| `@spark/sheet`, `@spark/atlas` | Named output |
| `@spark/=image` | Matching primary or sole image |
| `@RUN:spark/atlas` | Named output from a source run |

Use `./art status RUN --outputs` to find the step and output names. Exact paths take precedence over aliases. Give a name when the type is ambiguous. Plans list declared output names, types and paths. An empty primary path is supplied at execution. Cross-run reuse verifies the selected bytes and records provenance. Keep the source files and manifests. Keep linked files under their document’s folder.

## When a source needs review or recovery

Plan reports `source_review` for known sources and status reports it for finished steps with recorded inputs. `pass` and `fail` come from matching reviews, with a matching rejection taking precedence. `seen` records a look without a verdict, `measured only` means checks or health information exist, and `no record` means no such evidence. Decide whether to review the source before reuse.

Follow [run recovery](RUNS.md#status-and-recover). `./art recover RUN --again STEP --seed N --save NAME` also repeats that step and its dependents. For a carried step, use the source run’s manifest.

Recovery repeats affected steps when the main input digest matches and recorded linked files change without losing files needed by a finished step. If recovery keeps a finished result after source changes, reports a missing record for current linked files outside the run store, or refuses a changed pending input, plan again from the original brief to use the changed files. Keep both runs to bundle carried and completed steps together.
