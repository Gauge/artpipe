---
audience: caller
covers: [tools/artpipe/user_extensions.py]
verified: 4f35f1ff4
---
# User extensions
Read when: adding a graph, provider or check of your own

## Project overrides

Select a project with `ARTPIPE_PROJECT=NAME` or edit it with `./art config --project NAME`.
Its file is `projects/NAME/config.json` under the extensions directory. A project can set roles,
endpoints, device and the settings below. Explicit step fields take precedence over defaults.

```sh
./art config --project demo --set defaults.particles.fps=24 limits.file_size.min=256
```

`defaults.KIND.FIELD` takes a JSON value and applies to the named step kind. Use
`./art describe KIND` for its fields. `limits.NAME.min`, `.max` or `.eq` overrides the matching
bound of a user check. The result records `limit_origin: project` and `validated: false`.
Runs include the selected project and effective overrides in the configuration snapshot.

## Extension manifests

The extensions directory defaults to `data/artpipe/extensions/` in the runtime home.
Set `ARTPIPE_EXTENSIONS` or the install setting `extensions` to select another directory.
`./art describe extensions` lists valid graph, adapter and check manifests and their digests.
`./art doctor` validates manifests and reports problems. Selected programs run as child processes.
Give executable extensions the same trust you give software launched from your shell.

### Named ComfyUI graphs

Place `manifest.json` and the ComfyUI API export in `graphs/NAME/`. For this example, export a graph with an `EmptyImage` node numbered 1 connected to a `SaveImage` node numbered 2 and save it as `solid.api.json`. Name the extension folder `solid` and use this manifest.

```json
{
  "schema": "artpipe.graph/1",
  "graph": "solid.api.json",
  "block": "image",
  "inputs": {"width": {"node": "1", "field": "width", "type": "integer"}},
  "outputs": {"tile.png": "2"},
  "models": [],
  "nodes": ["EmptyImage", "SaveImage"]
}
```

```sh
./art plan '{"goal":"image","engine":"graph:solid","width":48,"seed":17}' --save solid
./art doctor --job solid
./art run solid --priority 1
```

Use the matching block as the goal or step kind. Scalar inputs accept `text`, `integer`, `number`
or `boolean`. Loader inputs accept `image`, `audio` or `glb` according to the node field.
Declare every loader file and list the node classes and model record IDs used by the graph.
A declared input named `seed` binds the job seed. Other graph seeds come from the API export.
The saved job pins the manifest and graph together. The supplied-graph runner verifies pins,
checks live node availability and submits through the shared broker. The run manifest and
`graph.json` carry the extension digest. Use `@asset/tile.png` to chain the image from the example.

### Provider adapters

Place the executable and `manifest.json` in `adapters/NAME/`. For example, an executable
named `review` can declare the judge role.

```json
{
  "schema": "artpipe.adapter/1",
  "executable": "review",
  "roles": ["judge"],
  "blocks": {"review_view": {"support": "native"}},
  "timeout": 30
}
```

Choose the adapter with `endpoints.ENDPOINT.type=adapter:NAME` and bind the appropriate role
to `ENDPOINT`. A block row has support `native`, `emulated` (with a `method`), or `unsupported`.
Requests and replies each consist of one JSON object. Requests on stdin include `schema`,
`role`, `block`, public endpoint coordinates and the key, if any. Executables write replies on
stdout. The endpoint timeout takes precedence over the manifest timeout, whose default is 30 seconds.

- Use block `ask` for `vision` or `describe`. Requests carry a prompt and encoded images and
  replies carry `text`.
- Use block `review_view` for `judge`. Requests carry the candidate path, optional front
  reference and review details. Replies include boolean `accept`, numeric `score` in 0–10
  and text `summary`. Ranked reviews record the digest and reuse matching logged replies.
- Use a `provider` step for `generate`. Supply the block, request object, optional input files
  and a `save` object mapping file leaves to media types. The request also includes the seed and
  absolute `output_dir`. Write the declared files there and reply with `{"files":[...]}` listing
  their leaves. `provider.json` records the endpoint, extension digest, block and file list.

### User checks

Place the executable and `manifest.json` in `checks/NAME/`.

```json
{
  "schema": "artpipe.check/1",
  "executable": "measure",
  "measure": "File size in bytes",
  "inputs": ["image"],
  "cost": {"cpu_s": 0.01},
  "limits": {"min": 256}
}
```

`./art inspect --list` shows the check as `user:file_size` when the folder is named `file_size`.
Run it with `./art inspect IMAGE --checks user:file_size`. A manifest may require `ref` as well
as `image`. The executable receives the absolute input paths under `inputs` and the effective
`limit`. Its reply gives boolean `pass`, numeric `value` and the same `limit` object. Artpipe
checks the verdict against the measurement and records advisory status, limit origin and digest.

### Component records

A named graph may load a weight file that belongs to no model family. Pin it with a record in
`components/ID.json`. The record gives schema `artpipe.model/1`, `record: "component"`,
`origin: "local"`, the ID, a `group`, the install `path` under `models/` or `comfyui/models/`
(a `.safetensors` file), its `sha256` and `bytes`, `source.url` and `terms.license`.

```json
{"schema": "artpipe.model/1", "record": "component", "origin": "local", "id": "tile-lora",
 "group": "tile-lora", "path": "models/loras/tile.safetensors", "sha256": "<64 hex digits>",
 "bytes": 151000000, "source": {"url": "https://example.com/tile-lora"},
 "terms": {"license": "apache-2.0"}}
```

List the ID under the graph's `models`. A record may not reuse a shipped ID or pinned path.
`./art doctor` reports invalid records. Local records never enter the public model table.
For a variant of an existing family, use `./art register` instead.
