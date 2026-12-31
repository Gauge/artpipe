FOLDER = "comfyui/models/"
FILES = {"512": FOLDER + "diffusion_models/direct3d_v3_1.1_512_int8_convrot.safetensors",
         "1024": FOLDER + "diffusion_models/direct3d_v3_1.1_1024_int8_convrot.safetensors",
         "vision": FOLDER + "clip_vision/dino_v3_vit_h_bf16.safetensors",
         "matte": FOLDER + "background_removal/birefnet.safetensors"}


def stages(step):
    """Grids that run one after the other. At full strength the finer one starts from the surface of the coarser one.
    Below that it starts from the given mesh, which the coarser grid would only blur."""
    return [512, 1024] if step["resolution"] == "1024" and step["strength"] == 1 else [int(step["resolution"])]


def need_mib(stage, patches):
    """Free graphics memory a stage asks for, from the size of its surface in patches of 8 cells.
    Measured peaks: 3466 MiB (13911 patches) and 4249 (39738) at 512, 5689 (69959), 10953 (170798) and 11792 (192255) at 1024.
    About 1 GB on top is for CUDA itself and gaps."""
    base, each = {512: (3500, .0435), 1024: (3100, .0525)}[stage]
    return max(4800, round(base + each * patches))


def weights(step, locks):
    """Pinned rows of the files this step loads."""
    names = [str(s) for s in stages(step)] + ["vision", "matte"]
    by_path = {row["path"]: row for row in locks}
    return [by_path[FILES[name]] for name in names]
