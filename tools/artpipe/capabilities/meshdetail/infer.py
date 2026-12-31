"""One part of Direct3D-V3 in its own process: a stage on the card, or the count before and the reduction after it.

run.py holds the card lease around the whole process of a stage, so its graphics memory is really free when the lease
ends. The other two parts cannot see the card.

Runs ComfyUI's own nodes and model as a library, so that the skip layers can stay in main memory. Inside the
shared server they alone take 5 GB at 1024, which does not fit beside the rest on a 16 GB card.
The work folder holds job.json and input.safetensors. A stage leaves the prepared latent.safetensors for the next one, the
last one leaves fine.safetensors.
"""
import json
from pathlib import Path
import sys
import time

TOOLS = str(Path(__file__).resolve().parents[2])


def keep_skips_in_main_memory(model):
    """The first half of the blocks saves its results for the second half. Keep them off the card and fetch one at a time."""
    import torch
    from torch.overrides import TorchFunctionMode

    count = len(model.blocks) - 1 - len(model.blocks) // 2

    class Hold(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.new_empty and len(args) == 2 and len(args[1]) == 4 and args[1][0] == count \
                    and tuple(args[1][1:]) == tuple(args[0].shape):
                return torch.empty(args[1], dtype=args[0].dtype, device="cpu", pin_memory=args[0].is_cuda)
            return func(*args, **(kwargs or {}))

    def fetch(module, args, kwargs):
        if kwargs.get("skip") is not None:
            kwargs["skip"] = kwargs["skip"].to(args[0].device)
        return args, kwargs

    for block in model.blocks:
        if hasattr(block, "skip_linear"):
            block.register_forward_pre_hook(fetch, with_kwargs=True)
    return Hold()


def note(name, started):
    import torch
    row = {"part": name, "seconds": round(time.monotonic() - started, 1)}
    if torch.cuda.is_available():
        from step_measure import process_peak
        row["peak_mib"] = process_peak(torch)
        torch.cuda.reset_peak_memory_stats()
    print(json.dumps(row), flush=True)
    return row


def sample(job, weights, positive, negative, latent):
    from comfy import sample as sampling, sd
    from comfy_extras.nodes_custom_sampler import CFGOverride

    model = sd.load_diffusion_model(weights, disable_dynamic=True)
    hold = keep_skips_in_main_memory(model.model.diffusion_model)
    model = CFGOverride.execute(model, 4.0, .1, .9)[0]
    start = latent["samples"]
    with hold:
        done = sampling.sample(model, sampling.prepare_noise(start, job["seed"]), job["steps"], 1.0, "lcm", "simple",
                               positive, negative, start, denoise=job["strength"], disable_pbar=True, seed=job["seed"])
    return dict(latent, samples=done)


def picture(job):
    """Image and mask as ComfyUI wants them."""
    import numpy as np
    from PIL import Image
    import torch
    import depth_map
    from comfy import bg_removal_model

    image = depth_map.eight_bit(Image.open(job["picture"])).convert("RGBA")
    data = torch.from_numpy(np.asarray(image).astype("float32") / 255)[None]
    if job["cut"]:
        return data[..., :3], data[..., 3]
    return data[..., :3], bg_removal_model.load(job["weights"]["matte"]).encode_image(data[..., :3], image_size=1024)


def first(job, folder, log):
    """Conditioning from the picture and the mesh, then the first stage."""
    from safetensors.torch import load_file
    from comfy import clip_vision, model_management
    from comfy_api.latest import Types
    from comfy_extras import nodes_direct3d_v3 as nodes

    at = time.monotonic()
    image, mask = picture(job)
    log.append(note("cut out", at))
    model_management.unload_all_models()
    at = time.monotonic()
    mesh = load_file(folder / "input.safetensors")
    mesh = Types.MESH(vertices=mesh["vertices"][None], faces=mesh["faces"][None])
    vision = clip_vision.load(job["weights"]["vision"])
    nodes.STAGES = tuple(job["stages"])     # no features for a stage that does not run
    positive, negative, latent = nodes.Direct3DV3Conditioning.execute(vision, str(job["stages"][0]), mesh, image, mask).result
    log.append(note("read", at))
    model_management.unload_all_models()
    return positive, negative, latent


def save(positive, negative, latent, path):
    from safetensors.torch import save_file

    frame = latent["direct3d_frames"][0]
    save_file({"positive": positive[0][0].contiguous(), "negative": negative[0][0].contiguous(), "samples": latent["samples"].contiguous(),
               "coords": latent["direct3d_coords"], "center": frame["center"]},
              path, {"scale": repr(frame["scale"]), "stage": str(latent["direct3d_resolution"])})


def load(path):
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        meta, data = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    grid = {"direct3d_coords": data["coords"], "direct3d_coord_counts": [len(data["coords"])], "direct3d_resolution": int(meta["stage"])}
    latent = {"samples": data["samples"], "direct3d_frames": [{"center": data["center"], "scale": float(meta["scale"])}], **grid}
    return [[data["positive"], dict(grid)]], [[data["negative"], dict(grid)]], latent


def count(job, folder):
    """Number of patches the first stage works on. This also brings ComfyUI's files into memory before the card is asked for."""
    from safetensors.torch import load_file
    from comfy import bg_removal_model, clip_vision, sample, sd  # noqa: F401
    from comfy_extras import nodes_custom_sampler, nodes_direct3d_v3 as nodes  # noqa: F401

    at = time.monotonic()
    mesh = load_file(folder / "input.safetensors")
    coords = nodes._mesh_patches(mesh["vertices"], mesh["faces"], job["stages"][0])[0]
    return {"part": "count", "seconds": round(time.monotonic() - at, 1), "patches": len(coords)}


def run(job, folder):
    from safetensors.torch import save_file
    from comfy import model_management
    from comfy_extras import nodes_direct3d_v3 as nodes

    log, stage = [], job["stage"]
    if stage == job["stages"][0]:
        positive, negative, latent = first(job, folder, log)
    else:
        positive, negative, latent = load(folder / "latent.safetensors")
    at = time.monotonic()
    latent = sample(job, job["weights"][str(stage)], positive, negative, latent)
    log.append(dict(note("sample", at), patches=latent["direct3d_coord_counts"][0]))
    model_management.unload_all_models()
    if stage != job["stages"][-1]:
        at = time.monotonic()
        following = str(job["stages"][job["stages"].index(stage) + 1])
        save(*nodes.Direct3DV3UpsampleStage.execute(positive, latent, following).result, folder / "latent.safetensors")
        log.append(note("prepare", at))
        return log
    at = time.monotonic()
    mesh = nodes.Direct3DV3Decode.execute(latent).result[0]
    log.append(dict(note("surface", at), faces=mesh.faces.shape[1]))
    save_file({"vertices": mesh.vertices[0].contiguous(), "faces": mesh.faces[0].contiguous()}, folder / "surface.safetensors")
    return log


def lossless(vertices, faces, folder, keep):
    """Drop faces that change the surface by less than half a cell of the fine grid. The grid gives millions of them."""
    import subprocess
    import numpy as np
    import trimesh
    from paths import find_command

    tool = find_command("gltfpack")
    if not tool:
        raise FileNotFoundError("gltfpack is missing, see ./art doctor")
    raw, small = folder / "surface.glb", folder / "small.glb"
    trimesh.Trimesh(vertices, faces, process=False).export(raw)
    subprocess.run([tool, "-i", str(raw), "-o", str(small), "-si", f"{keep / len(faces):.6f}", "-se", "0.0005", "-noq"],
                   check=True, capture_output=True)
    mesh = trimesh.load(small, force="mesh", process=False)
    return np.array(mesh.vertices, "<f4"), np.array(mesh.faces, "<i8")


def reduce(job, folder):
    """Bring the surface to the asked size on the processor, in a process that cannot see the card."""
    from safetensors.numpy import load_file, save_file
    import torch
    from comfy_extras.mesh3d.postprocess.qem_decimate import QEMConfig, qem_simplify

    at = time.monotonic()
    data = load_file(folder / "surface.safetensors")
    vertices, faces = data["vertices"], data["faces"]
    if len(faces) > 4 * job["faces"]:
        vertices, faces = lossless(vertices, faces, folder, 4 * job["faces"])
    if len(faces) > job["faces"]:
        with torch.inference_mode():
            result = qem_simplify(torch.from_numpy(vertices), torch.from_numpy(faces), job["faces"], config=QEMConfig())
        vertices, faces = result[0].numpy(), result[1].numpy()
    save_file({"vertices": vertices, "faces": faces}, folder / "fine.safetensors")
    return {"part": "reduce", "seconds": round(time.monotonic() - at, 1), "faces": len(faces)}


def main():
    folder = Path(sys.argv[1])
    job = json.loads((folder / "job.json").read_text())
    sys.path[:0] = [job["comfyui"], TOOLS]
    sys.argv = sys.argv[:1]     # ComfyUI reads options from here
    from comfy.cli_args import args
    args.disable_dynamic_vram = True
    import torch
    import capacity

    torch.set_num_threads(capacity.threads(8))
    if job["stage"] in ("count", "reduce"):
        args.cpu = True
        log = [{"count": count, "reduce": reduce}[job["stage"]](job, folder)]
    else:
        import comfy_server

        need = job["vram_mib"]
        free = comfy_server.make_room(lambda: torch.cuda.mem_get_info()[0] // 2**20, need)
        if free < need:
            raise RuntimeError(f"The {job['stage']} stage needs {need} MiB of free graphics memory, {free} MiB are free"
                               + (". Resolution 512 needs less" if job["stage"] == 1024 else ""))
        with torch.inference_mode():
            log = run(job, folder)
    (folder / f"stage{job['stage']}.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()
