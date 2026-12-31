# Artpipe

A command-line toolkit that makes art assets for most purposes: 2D pictures, layers and sprites, plus sound, video and 3D. It works
through a calling AI agent, by hand, or from simple screens in ComfyUI. Tools, models and results stay in this folder.

## Install

Use x86-64 Linux or Windows with Git and about 30 GiB free. For pictures, an NVIDIA card with a current CUDA driver and 16 GiB of VRAM is recommended.
Open a terminal beside `art.py` and run `./art setup --guided` on Linux or
`art setup --guided` on Windows (`.\art setup --guided` in PowerShell).
Setup shows the downloads and offers to start the picture screens. See the
[setup guide](docs/artpipe/SETUP.md).

## First picture

Run `./art setup`. If it returns `ask`, record your answers with its `set` command.
An agent without anyone to answer can run `./art setup --unattended`.
Read the [picture workflow](docs/artpipe/workflows/how-a-picture-is-made.md), then
plan a draft. This example explicitly chooses Klein and its sampling settings.

```sh
./art route image
./art describe image
./art plan '{"goal":"image","seed":17,"prompt":"A friendly robot gardener","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024]}' --save first-picture --brief
./art doctor --job first-picture
./art install --dry-run --job first-picture
```

Use a fresh name throughout if `first-picture` already exists. Read `not_ok` and
each step's `runnability`. If doctor reports `multi_gpu_unconfigured`,
choose a card from `./art host` and set `gpu_device` as described in the
[setup guide](docs/artpipe/SETUP.md#two-nvidia-cards). Run the returned `setup_fix_cmd` for tools and `fix_cmd`
for weights if needed. For a missing server, follow `start_cmd` or run
`./art comfy start --job first-picture`. Repeat doctor and resolve any remaining
requirements before running. Record any downloads in the [licence ledger](docs/artpipe/SETUP.md).

```sh
./art run first-picture
```

Follow any `next` command in the result. Use the returned path with
`./art status MANIFEST`, then open the image. Check the whole frame and detail at
full size. If it needs changes, `./art next RUN/asset` gives the options.
See [review and delivery](docs/artpipe/RUNS.md#bundles) when you have a usable take.

## ComfyUI screens

After setup, use the [simple screens](docs/artpipe/COMFY-APPS.md) to generate,
change and cut out pictures in a browser.

## Sound

Make effects, ambience, music and dialogue. Fast tempos can slow, and lyric checks can mishear words. [Sound workflow](docs/artpipe/workflows/audio.md)

## Video

Make clips from words or stills, then edit or assemble them. Lipsync can miss small or side-view mouths. [Video workflow](docs/artpipe/workflows/motion-video.md)

## 3D

Make models and scenes, rig characters and export directional sprites. Thin features can merge, and the model can guess unseen backs. [3D workflow](docs/artpipe/workflows/3d.md)

## Licence

Artpipe is under the [Apache License 2.0](LICENSE). Models and tools it downloads have their [own terms](docs/artpipe/LICENSES.md).

## Guides

Agents start with [AGENTS.md](AGENTS.md). More: [guide](docs/artpipe/README.md), [installing](docs/artpipe/SETUP.md),
[licences](docs/artpipe/LICENSES.md), [1.0 release notes](docs/artpipe/RELEASE-1.0.md).
