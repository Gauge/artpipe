---
audience: caller
covers: [tools/artpipe/main.py, tools/artpipe/steer.py, tools/artpipe/runs.py, tools/artpipe/set_registry.py, tools/artpipe/installation.py, tools/artpipe/model_fetch.py, tools/artpipe/art_config.py]
verified: 4f35f1ff4
---
# Error codes
Read when: a `./art` command fails and reports a `code`

Raised failures name their `code`; `type` is that code under a fixed namespace and `title` a readable form of it. `detail` carries the message. `retryable` says whether running the same command again can succeed: it is true only when the cause is a timeout or a dropped connection, so read the flag on the returned error. A code may also carry `fix_cmd` or other remedy fields; the last column explains how to use them. Returned failures and diagnostic `problems` entries can use a smaller shape without `type`, `title`, `detail`, or `retryable`.

| `code` | Retryable | What it means | What to do next |
|---|---|---|---|
| `invalid_request` | false | The command line or a job document was rejected: an unknown argument, an unknown kind, or JSON that does not parse. | Fix the command or the document. For an unsupported field, `fix_cmd` opens the step kind’s schema. |
| `runtime_error` | depends | A failure the CLI cannot name more precisely. Retryable is true only when the cause is a timeout or a dropped connection. | Read `detail`. When a run is involved, check `./art status MANIFEST`. |
| `unknown_goal` | false if raised; absent if returned | `./art route GOAL` named neither a goal nor a step kind. | Choose a goal from `blocks`, or see `valid` and `fix_cmd` for a mistyped name. An unrelated goal can return this result directly without the standard envelope. |
| `missing_steps` | false | The job document holds a bare step instead of a `steps` array. | Run `fix_cmd`, which wraps the step in a `steps` array. |
| `invalid_bundle` | false | `./art bundle` named IDs that are not unique, not finished, or not eligible. | Read `valid` for the eligible IDs, or run `fix_cmd`. |
| `acceptance_failed` | false | A step's output was rejected by an integrity or health check before any ComfyUI graph ran. | Check `./art status MANIFEST` and the run's error log. `manifest` names the run. |
| `execution_failed` | false | A step raised before any ComfyUI graph ran. | Check `./art status MANIFEST` and the run's error log. `manifest` names the run. |
| `missing_dependencies` | false | A required tool or a pinned model weight is missing or changed. | Use `setup_fix_cmd` for missing tools and `fix_cmd` for missing downloadable weights. Changed files are preserved, and that failure does not provide a download `fix_cmd`. For a local-only pin, get the pinned file from its owner or select a compatible model. |
| `download_failed` | false | A pinned download could not be completed or did not match its digest. | Run `fix_cmd` to try that component again. |
| `model_paths` | false | ComfyUI model-path registration failed. | Run `fix_cmd`. If `model_paths_restart` is present, follow its `detail`: stop the managed server when idle, rerun the install to register the folders, then run `start_cmd`. |
| `setup_required` | false | Download permission or the model storage limit is not configured. | Ask your user and run `fix_cmd`. If nobody can answer, `./art setup --unattended` defaults to allowing downloads within a disk-based storage limit. See [setup defaults](SETUP.md). `missing` names the answers needed. |
| `downloads_disabled` | false | Downloads are configured as `no`. | Ask your user, then run `fix_cmd`. |
| `confirm_download` | false | Downloads are `ask_each_time` and this fetch is not confirmed. | Ask your user, then run `fix_cmd`, which adds the `confirm_flag` flag. |
| `storage_limit_exceeded` | false | The fetch would push the models folder past the configured limit. | Ask your user. `current_models_gb`, `download_bytes` and `limit_bytes` say by how much. |
| `network_offline` | false | The network could not be reached while resolving or downloading a model. | Use `fix_cmd` for the suggested cached-model or local-registration alternative, or retry when the network is back. |
| `key_missing` | false | The endpoint's API key environment variable or key file is unset, missing or empty. | `detail` names the variable or file and how to set it. |
| `key_unreadable` | false | The key file cannot be read, or holds no value at the path inside it. | `detail` names the file and how to repair it. |
| `terms_unrecorded` | false | The endpoint needs user approval before Artpipe can send inputs. | If you know there are no per-token or per-request costs, record `endpoints.NAME.metered=false` with `--by caller`. Otherwise ask your user and follow the command in the error. |
| `role_unset` | false | No endpoint is configured for the role. | Run `./art config`, then set the role `detail` names. |
| `endpoint_unknown` | false | The role names an endpoint that is not defined. | `detail` names the endpoint and the command that repairs it. |
| `provider_unsupported` | false | The endpoint's type is not one the role accepts. | `detail` names the types the role accepts. |
| `endpoint_incomplete` | false | The endpoint has no `url` or no `model`. | `detail` names the missing field and the command that sets it. |
| `policy_refused` | false | A candidate cannot be accepted into the registry: its recipe is missing or not rerunnable, its gate did not pass, or its blind reviews are too few or too low. | `detail` names the condition. Satisfy it, then accept again. |

Two refusals are returned rather than raised and so carry no `retryable`: `manual_setup`, when setup needs manual steps, and `comfy_unmanaged`, when the address is not a server this project manages.
