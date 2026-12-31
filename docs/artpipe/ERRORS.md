---
audience: caller
covers: [tools/artpipe/main.py, tools/artpipe/steer.py, tools/artpipe/runs.py, tools/artpipe/set_registry.py, tools/artpipe/installation.py, tools/artpipe/model_fetch.py, tools/artpipe/art_config.py]
verified: 7752c897f
---
# Error codes
Read when: an Artpipe command reports a `code`

Read `detail`, `retryable` and any `fix_cmd`. `retryable` is true only after a timeout or a dropped connection, when the same command can succeed. Returned diagnostics can have fewer fields than raised errors. For a failed run, start with `./art status MANIFEST` and `error.log`, then follow [recovery and collection](RUNS.md#status-and-recover).

| Code or condition | Next action |
|---|---|
| `invalid_request`, `unknown_goal`, `missing_steps` | Check `./art route` and `./art describe KIND`. For an explicit job put its step objects under `steps`. |
| `invalid_bundle` | Use the eligible unique IDs reported in `valid` or by the plan or status. |
| `acceptance_failed`, `execution_failed`, `runtime_error` | Read the run diagnostics. Check prompt state before retrying. |
| `missing_dependencies` | Read what is missing, changed or awaiting local registration. Use `setup_fix_cmd` when the tool has a setup stage and `fix_cmd` when provided. Changed files are kept. Supply trusted pinned copies or choose a compatible model for local-only files. |
| `download_failed`, `network_offline` | Follow the returned fix or local alternative. For offline choices use `./art models --for GOAL --offline`. |
| `model_paths`, `model_paths_restart` notice | Follow [model path recovery](SETUP.md#check-a-job). |
| `setup_required`, `downloads_disabled`, `confirm_download`, `storage_limit_exceeded` | Read the returned setting, limit or consent requirement. Ask the user before changing permission or the cap. Install cap details are under `storage_error`; free disk can fail separately. |
| `key_missing`, `key_unreadable`, `role_unset`, `endpoint_unknown` | Use `./art config` and repair the named setting. |
| `provider_unsupported`, `endpoint_incomplete` | Choose a supported endpoint type or an adapter declaring the role. OpenAI needs `url` and `model`. ComfyUI needs `url`. |
| `terms_unrecorded` | Read the reported endpoint setting, then follow the [commands to record endpoint consent](SETUP.md#configure). |
| `policy_refused` | Read the missing recipe, check or review requirement before trying acceptance again. |
| `manual_setup`, `comfy_unmanaged` | Follow the manual steps or select the managed server. |
