---
audience: caller
covers: [art.cmd, tools/artpipe/bootstrap_python.ps1, tools/artpipe/setup_windows.py]
verified: 7752c897f
---
# Install Artpipe on Windows
Read when: installing on Windows

Install [Git for Windows](https://gitforwindows.org/) and unpack or clone Artpipe. Run `art setup --guided` in Command Prompt or `.\art setup --guided` in PowerShell, from an interactive terminal in the checkout.

The launcher finds Python 3.11.4 or newer or offers the pinned Python download in guided setup. Automatic tool setup needs x86-64 Windows. The `ARTPIPE_PYTHON` override is checked for Python version. Guided setup reuses saved answers and asks about any still needed. Rerun it to continue after interruption. Open the [editable workflows](COMFY-WORKFLOWS.md) from the printed links. Generating, changing, enlarging and cutting out by name need a supported NVIDIA driver and graphics processor. **Cut out what stands in front** can run on the processor.

Setup, start and the foreground cutout are tested on Windows Server without a graphics card. Windows with an NVIDIA card and Blender workers on Windows are not tested.

For machine-readable setup use `.\art setup`. If Python is missing, use guided setup first or supply it. Keep job paths relative to the checkout, with forward slashes.

## Other tools

Automatic setup covers Python, uv, FFmpeg, the project-local Visual C++ runtime and the pinned ComfyUI environment. `manual_setup` can identify unsupported stages or an unsupported Windows architecture. For Linux-only stages use Windows Subsystem for Linux 2 with [graphics processor passthrough](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gpu-compute) and [Linux setup](SETUP.md). Keep that checkout on the Linux filesystem.

1. For Blender workers, use the corresponding portable Windows Blender ZIP. Verify its SHA-256, record the source and licence, and unpack under `packages`.
2. Set `ARTPIPE_BLENDER` to the full path to `blender.exe`. Follow the worker’s Windows package requirements before installing its dependencies.
