# provider

Generate files through the configured provider adapter.

Read when: generating outputs through a configured `roles.generate` provider adapter subprocess.

## Usage

Configure `roles.generate` to an adapter endpoint (`./art config`). Set `block` (a block declared by the adapter), `request` (block parameters), `save` (nonempty map of plain output filenames with 2–5 character lowercase extensions, never `provider.json`, to matching media types), and optional ordered `files`:

```sh
./art plan '{"goal":"provider","block":"image","request":{"prompt":"A ceramic cup"},"save":{"image.png":"image"},"seed":17}' --save ext-gen
./art doctor --job ext-gen
```

At runtime, the adapter receives `block`, `request`, `seed`, resolved `files` and the step output directory, and must write every declared file in `save` inside that directory. `provider.json` records the adapter metadata, digest, endpoint name, block and returned file list.

## Review

Inspect delivered files and check provider.json for the adapter and its digest.

Run `./art describe provider --full` for fields, defaults, outputs and requirements.
