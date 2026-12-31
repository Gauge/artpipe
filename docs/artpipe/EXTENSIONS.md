---
audience: caller
covers: [tools/artpipe/user_extensions.py]
verified: 7752c897f
---
# User extensions
Read when: registering your own workflow, provider or measurement

Set `ARTPIPE_PROJECT=NAME` to select a project: `./art config` then reads and changes its settings. `--project NAME` does so for one command. The settings file is `projects/NAME/config.json` under the extensions directory. `defaults.KIND.FIELD` fills omitted step fields. `limits.NAME.min`, `.max` or `.eq` changes the matching user-check bound. Results mark such limits as project values and unvalidated.

Put extensions under runtime `data/artpipe/extensions/`, or set `ARTPIPE_EXTENSIONS`. Use `./art describe extensions` to list manifests and problems. Execute only trusted adapters and checks.

## Named ComfyUI graphs

Put `manifest.json` and the exported graph in `graphs/NAME/`. For an EmptyImage connected to SaveImage through nodes 1 and 2:

```json
{"schema":"artpipe.graph/1","graph":"solid.api.json","block":"image",
 "inputs":{"width":{"node":"1","field":"width","type":"integer"}},
 "outputs":{"tile.png":"2"},"models":[],"nodes":["EmptyImage","SaveImage"]}
```

Select `"engine":"graph:NAME"` in the matching block. Scalar inputs accept `text`, `integer`, `number` and `boolean`. File inputs accept `image` for image or mask loaders, `audio` for the audio loader and `glb` for the three-dimensional model loader. Declare every file input, model record ID and used node class. An integer `seed` input binds the job seed. Other seeds stay in the graph. The plan pins the extension digest. Check [preflight](COMFY.md#supplied-graphs) before running.

## Provider adapters

Put an executable and `manifest.json` in `adapters/NAME/`.

```json
{"schema":"artpipe.adapter/1","executable":"review","roles":["judge"],
 "blocks":{"review_view":{"support":"native"}},"timeout":30}
```

Roles are `vision`, `describe`, `judge` and `generate`. Each block declares `native`, `emulated` with a `method`, or `unsupported` in `support`. Configure `endpoints.ENDPOINT.type=adapter:NAME`, then bind the role. Apply [endpoint consent](SETUP.md#configure). The endpoint timeout overrides the manifest timeout, which defaults to 30 seconds.

Read one JSON request on standard input and write one JSON object to standard output. Requests include `schema`, `role`, `block`, public endpoint coordinates and the credential `key` when configured. Keep the credential out of replies.

- `ask` for `vision` or `describe` receives `prompt` and encoded `images`. Return `text`.
- `review_view` for `judge` receives `image`, optional `front` and review details. Return boolean `accept`, numeric `score` from 0 to 10 and text `summary`.
- For `generate`, use a `provider` step. Its `save` maps output filenames to media types. Write the files under the request’s `output_dir` and reply with `{"files":[...]}` listing the filenames. See `./art describe provider --full` for the step fields.

## User checks

Put an executable and `manifest.json` in `checks/NAME/`.

```json
{"schema":"artpipe.check/1","executable":"measure","measure":"File size in bytes",
 "inputs":["image"],"cost":{"cpu_s":0.01},"limits":{"min":256}}
```

List `image` and optionally `ref` in `inputs`. Declare one numeric bound in `limits` with `min`, `max` or `eq`. Run `./art inspect IMAGE --checks user:NAME` and add `--ref IMAGE` when required. The request includes absolute paths under `inputs` and the effective `limit`. Reply with boolean `pass`, numeric `value` and the same `limit`. Artpipe verifies the verdict and records the limit’s origin.

## Component records

Pin a standalone weight file in `components/ID.json` and list its ID in the graph’s `models`. Replace the example metadata and digest with those of the actual file.

```json
{"schema":"artpipe.model/1","record":"component","origin":"local","id":"tile-lora",
 "group":"tile-lora","path":"models/loras/tile.safetensors",
 "sha256":"0000000000000000000000000000000000000000000000000000000000000000",
 "bytes":151000000,"source":{"url":"https://example.com/tile-lora"},
 "terms":{"license":"apache-2.0"}}
```

Use a `.safetensors` path under `models/` or `comfyui/models/`. Use a unique component ID and path. Reusing a shipped ID or an existing pinned path fails. `./art doctor` reports invalid records. Use [model registration](MODELS.md#swaps) for a variant of an existing family.
