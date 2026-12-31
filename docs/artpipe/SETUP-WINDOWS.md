---
audience: caller
covers: [art.cmd, tools/artpipe/bootstrap_python.ps1, tools/artpipe/setup_windows.py]
verified: 4f35f1ff4
---
# Install Artpipe on Windows
Read when: the machine runs Windows

Install [Git for Windows](https://gitforwindows.org/) and make sure `git` works in
a new terminal. Unpack or clone Artpipe into a short path such as `C:\artpipe`.
Open a terminal in that folder. In Command Prompt run `art setup --guided`.
In PowerShell run `.\art setup --guided`.

Setup finds 64-bit Python 3.11.4 or newer or offers to download its pinned
copy. It asks about downloads, model storage and commercial use, then shows the
sizes before installing. Press Enter to accept a suggestion. Rerun the same
command to resume after stopping it. Use the links it prints to open the
[picture screens](COMFY-APPS.md).

Generate pictures, Change a picture and cutting out by name need an NVIDIA card
with a current driver. Without one, Cut out works on the processor for what stands
in front. Photo and Painting require the optional Z-Image model, available through
`.\art install --component zimage`.

The Windows launcher also takes ordinary commands such as `.\art list` and
`.\art setup` for JSON. Keep job paths relative to the checkout with forward slashes.
The project's GitHub checks run guided setup on Windows Server without a graphics
card, in a folder with a space in its name. They install ComfyUI and its tools,
start it on the processor and open all three links. The Cut out screen has also made
a clean cutout there. Generating pictures with an NVIDIA card on Windows is untested.

## Other tools

Automatic setup covers Python, uv, FFmpeg, a project-local Visual C++ runtime
and the pinned ComfyUI environment.
Stages that need another Windows build report that they are unavailable.
For those, Artpipe can run under WSL2 with
[GPU passthrough](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gpu-compute)
and the [Linux setup](SETUP.md). Keep that checkout on the Linux filesystem.

1. For Blender workers, use the corresponding portable Windows Blender ZIP. Verify its SHA-256, record the source and licence, and unpack under `packages`.
2. Set `ARTPIPE_BLENDER` to the full path to `blender.exe`. Follow the worker's Windows package requirements before installing its dependencies.
