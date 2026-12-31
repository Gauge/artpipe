# comfygraph

Run a supplied ComfyUI API graph with declared file bindings, values and outputs.

Preflight checks installed node types and inputs, hash pins for every weight file and known node and model licences.
A missing node reports the ./art comfy node add request. An unpinned weight reports the register or install request.
Files bind to LoadImage, LoadImageMask, LoadAudio and Load3DAdvanced inputs. Values replace scalar inputs only.
Each saved node writes its own files. Extra batch members follow as NAME-0002.png and so on.
It runs through the broker on the shared server. graph.json records the bound graph hash, ComfyUI and node commits, model hashes and seeds.
Try new nodes or graphs in the sandbox first. See docs/artpipe/COMFY.md.

## Example brief

```json
{"goal": "comfygraph", "graph": "$graph", "set": {"6.text": "A small brass lantern on a stone step"}, "save": {"image.png": "9"}}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe comfygraph --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `graph` | `json` | Optional | ComfyUI API-format graph (Save (API) in ComfyUI), required for a one-off graph. |
| `files` | list of `image` or `audio` or `glb` | Optional | Files bound to loader inputs with set, for example {"10.image": {"file": 0}}. |
| `named_graph` | `object` | `null` | Pinned extension identity written by planning with engine graph:NAME. |
| `set` | `object` | `null` | NODE.INPUT to a value or {"file": INDEX}. Pin every seed here or in the graph. |
| `save` | `object` | Required | Output file name to the id of a node with filename_prefix, for example {"image.png": "9"}. |

## Outputs

Primary file `graph.json` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `graph.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages |  |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| Unknown | Unknown | Unknown | Unknown |

## Review

Inspect every saved output at its target size. Check graph.json for the graph hash, node commits, model hashes and licences.

Use `./art describe comfygraph --full` for integrity overrides.
