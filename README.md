# Artpipe

A command-line toolkit that makes art assets for most purposes: 2D pictures, layers and sprites, plus sound, video and 3D. It works
through a calling AI agent, by hand, or from editable workflows in ComfyUI. Tools, models and results stay in this folder.
Use Artpipe for AI art generation and tooling workflows on your own computer, across any kind of project.

## Install

Use x86-64 Linux or Windows with Git and about 30 GiB free. For pictures, an NVIDIA card with driver 580 or newer and 16 GiB of VRAM is recommended.
Open an interactive terminal beside `art.py`. Run `./art setup --guided` on Linux, `art setup --guided` in Windows Command Prompt, or `.\art setup --guided` in PowerShell. For scripts and agents run `./art setup` for machine-readable questions and commands. See the [setup requirements](docs/artpipe/SETUP.md) and [editable ComfyUI templates](docs/artpipe/COMFY-WORKFLOWS.md).

## First picture

Read the [picture workflow](docs/artpipe/workflows/how-a-picture-is-made.md). Use `./art route image` to choose a model and settings and `./art describe image` for fields. This example plans a draft with an explicit choice.

```sh
./art plan '{"goal":"image","seed":17,"prompt":"A ceramic cup with a blue handle","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024]}' --save first-picture --brief
./art doctor --job first-picture
./art install --dry-run --job first-picture
```

If the plan returns `saved_as`, use that name throughout. Read doctor’s `not_ok` and each step’s `runnability`. Follow its fix or start commands and confirm requirements before running `./art run first-picture`.

Follow the returned `next`. Use `./art status MANIFEST` with the returned manifest path. Look at the whole image and the details at full size. `./art next RUN/asset` gives follow-up choices. See [review and delivery](docs/artpipe/RUNS.md#bundles).

[Start as an agent](AGENTS.md) · [Caller guide](docs/artpipe/README.md) · [Sound](docs/artpipe/workflows/audio.md) · [Video](docs/artpipe/workflows/motion-video.md) · [3D](docs/artpipe/workflows/3d.md) · [Capabilities and limits](docs/artpipe/RELEASE-1.0.md)

Artpipe uses the [MIT License](LICENSE). Downloaded models and tools have [their own terms](docs/artpipe/LICENSES.md).
