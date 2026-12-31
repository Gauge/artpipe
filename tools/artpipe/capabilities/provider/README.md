# provider

Generate files through the configured provider adapter.

Configure roles.generate to an adapter endpoint. The adapter receives the block, request, seed, resolved files and output directory. It writes the declared outputs inside that directory.

## Example brief

```json
{"goal": "provider", "block": "image", "request": {"prompt": "A ceramic cup"}, "save": {"image.png": "image"}}
```

## Options

See `./art describe provider --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `files` | list of `image` or `audio` or `glb` or `video` or `json` | Optional | Input files supplied to the adapter in order. |
| `adapter_pin` | `object` | `null` | Provider identity recorded by planning. |
| `block` | `str` | Required | Block declared by the adapter. |
| `request` | `object` | Required | Block parameters for the adapter. |
| `save` | `object` | Required | Nonempty map of output filenames (plain name with 2..5 char lowercase extension, not provider.json) to media types matching each extension. |

## Outputs

Primary file `provider.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `provider.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages |  |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| Unknown | Unknown | Unknown | Unknown |

## Review

Inspect delivered files and check provider.json for the adapter and its digest.

Use `./art describe provider --full` for integrity overrides.
