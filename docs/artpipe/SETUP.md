---
audience: caller
covers: [tools/artpipe/setup_runtime.py, tools/artpipe/setup_settings.py, tools/artpipe/setup_tools.py, tools/artpipe/art_config.py, tools/artpipe/paths.py]
verified: 7752c897f
---
# Install Artpipe
Read when: installing, configuring endpoints or choosing a graphics processor

Run `./art setup --guided` by itself in an interactive terminal beside `art.py`. It reports download sizes, offers to start ComfyUI and prints [template links](COMFY-WORKFLOWS.md). Automatic setup supports x86-64 Linux with glibc and [x86-64 Windows](SETUP-WINDOWS.md), with a smaller set of tools on Windows.

Keep about 30 GiB free. For pictures, an NVIDIA card with 16 GiB of VRAM is recommended. Some work also runs [on 8 GiB](TIMES.md#cards-with-8-gb), and many tools need only the processor. AMD and Intel cards and hosts without a card cannot run CUDA jobs. macOS and ARM are not supported. The Kokoro voice needs the system package `espeak-ng`.

The pinned PyTorch build for CUDA 13.0 needs NVIDIA driver 580 or newer. Update the driver before installing or updating ComfyUI if setup reports an older one.

Run plain `./art setup` for machine-readable output. When it returns `action: ask_user`, start with `question`. Use the given `set` command with the user’s answers from `ask`. Required answers determine `complete`. An omitted commercial-use answer reads `unsure`. A complete setup points to goal discovery in `next`. `start` still lists goal-specific shortcuts.

When nobody can answer, `./art setup --unattended` fills unanswered fields. It allows downloads and budgets from measured model storage plus half the reported free space, adding zero when free space is unavailable. The storage walk can be partial. Confirm the caller’s provisional answers when the user is available. Answers live in `data/artpipe/setup.json` unless `ARTPIPE_SETUP_FILE` overrides it.

## Check a job

```sh
./art doctor --job JOB
./art install --dry-run --job JOB
```

Doctor fails when a step can never run on this machine and points to alternative routes. Read `not_ok`, each step’s `runnability` and the [resource estimates](TIMES.md). Follow `next` for the first unresolved prerequisite or to launch a ready job. `setup_fix_cmd` and `fix_cmd` still describe dependency repairs. If ComfyUI reports `model_paths_restart`, wait until the managed server is idle, follow `stop_cmd`, repeat the install and follow `start_cmd`. Never stop or restart it while another job uses it.

Install preview reports pin verification in `ok` and dependency readiness in `ready`. It lists the first components in `preview` for larger selections. Use `one_component` for one complete pin check or `details` for the full preview. If it returns `action: confirm_with_user`, wait for the owner’s answer before using `confirm_cmd`. Use `next` for the current prerequisite or an already authorized install. For doctor or install follow-ups with `--job -`, pass the same job JSON on standard input.

Repeat an interrupted install to reuse verified files. Review conflicts before moving unmanaged files. Use [ComfyUI maintenance](COMFY.md) for drift. Record verified downloads with `./art licenses --download ID` using the IDs from the runtime’s `data/artpipe/downloads.jsonl`. See `./art setup --help` for tool stages and `./art install --help` for weight selection.

For the CAD or Blender job fields and dependency check, see [scripted 3D builds](WORKBENCH-BUILD.md).

## Startup privacy

Artpipe turns off ONNX Runtime 1DS, Hugging Face and AlbumentationsX telemetry and Hugging Face CLI update checks for the command, its workers, managed ComfyUI starts and standalone tools such as Workbench and Refset. These process settings leave your account preferences and requested downloads alone. A running server keeps the environment it started with.

The [ONNX Runtime 1.32 switch](https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/Privacy.md#disabling-telemetry) covers 1DS builds on Linux, macOS and Windows, including official Windows wheels. Legacy Windows TraceLogging uses separate controls. External servers and third-party extensions can have their own network behavior.

## Configure

`./art config --offline` reports settings and their sources without endpoint requests. Use `./art config --full` to list settings, `./art config --explain KEY` for an individual field and `./art config --json-schema` for machine-readable field rules. Defaults yield to installation settings, project settings selected by `ARTPIPE_PROJECT`, then environment variables. Use `./art config --project NAME` to select the project for that command. See [project extensions](EXTENSIONS.md).

Declare a custom endpoint’s location and reference credentials with `key.env` or `key.file`. Keys are never stored or printed. A local ComfyUI address uses HTTP, a root path and localhost or an IPv4 loopback address. Keep a tunnel marked `self-hosted`. Declared operator and metering facts are bound to the host. Set `endpoints.comfy.shared_files=false` when the server uses separate files. Optional `roles.gate` supplies a hint for pictures and never decides acceptance.

For example, this adds an OpenAI-compatible vision endpoint, with its key in the environment variable `VLM_KEY`:

```sh
./art config --set endpoints.vlm.type=openai endpoints.vlm.url=https://HOST/v1 endpoints.vlm.model=NAME endpoints.vlm.key.env=VLM_KEY endpoints.vlm.location=third-party roles.vision=vlm
```

Sending inputs needs recorded user acceptance of terms, except for the built-in `local` endpoint, a ComfyUI on this host (`COMFY_PORT` or `endpoints.comfy.location=local`), an endpoint with user-declared `operator=self`, or an endpoint with `metered=false` recorded for its URL host by the caller or user; `metered=true` or `unknown` keeps that rule. <!-- policy -->

Replace `NAME` with the configured endpoint. When the user accepts its terms, record that with `./art config --set endpoints.NAME.terms.accepted_by=user --by user`. Only the user can declare who operates it. For their own server, use `./art config --set endpoints.NAME.operator=self --by user`. Use `third_party` for a hosted provider. When the caller knows there is no per-request or per-token charge, use `./art config --set endpoints.NAME.metered=false --by caller`.

## Two NVIDIA cards

Read `./art host`. Set `gpu_device=cuda:N` with `./art config --set gpu_device=cuda:N` or use `ARTPIPE_GPU_DEVICE`. Leave `CUDA_VISIBLE_DEVICES` unset. Use the same selector for plan, doctor, server and run. Use distinct ports for explicit server addresses. Each card has its own queue. System memory is shared. Set `small_gpu_device=cuda:M` to place supported finder and matte workers on the other card.

## Remove Artpipe

Check [runtime sharing](WORKTREE.md) before removing anything. Stop only your idle managed server with `./art comfy stop`. Deleting the folder also deletes your pictures. Copy what you need from `output/` and `comfyui/output/` first.
