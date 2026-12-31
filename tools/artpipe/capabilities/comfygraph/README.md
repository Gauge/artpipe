# comfygraph

Run a supplied ComfyUI API graph with declared file bindings, values and outputs.

Read when: running a supplied ComfyUI application programming interface (API) graph (`Save (API)` in ComfyUI) through the Artpipe broker with pinned inputs and provenance.

## Bindings and execution

Supply `graph` (for a one-off graph), `save` (output filenames mapped to `filename_prefix` node IDs; extra batch files follow as `NAME-0002.png`), and optional `files` and `set` (`NODE.INPUT` mapped to scalar values or `{"file": INDEX}` for `LoadImage`, `LoadImageMask`, `LoadAudio` and `Load3DAdvanced` inputs). Pin every seed in `set` or the graph.

```sh
./art plan '{"goal":"comfygraph","graph":"$graph","set":{"6.text":"A small brass lantern on a stone step"},"save":{"image.png":"9"},"seed":17}' --inputs '{"graph":"input/workflow.api.json"}' --save custom-graph
./art doctor --job custom-graph
```

Preflight verifies installed node types and inputs, weight hash pins and known licences: a missing node reports its `./art comfy node add` request, and an unpinned weight reports its register or install request. Execution runs on the shared server through the broker and writes `graph.json` with the bound graph hash, ComfyUI and node commits, model hashes and seeds.

Test unverified nodes or graphs in the sandbox first; see [ComfyUI management](../../../../docs/artpipe/COMFY.md).

## Review

Inspect every saved output at its target size. Check graph.json for the graph hash, node commits, model hashes and licences.

Run `./art describe comfygraph --full` for fields, defaults, outputs and requirements.
