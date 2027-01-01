"""Build one Pixal3D mesh with demand-loaded weights and per-view NAF projection."""
import argparse
import ctypes
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace

def _patch_hidden(*modules):
    dummy = SimpleNamespace(unique_id=None, prompt=None, extra_pnginfo=None)
    for module in modules:
        for node in vars(module).values():
            if isinstance(node, type) and hasattr(node, "hidden"):
                node.hidden = dummy


def trim_ram():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if trim := getattr(ctypes.CDLL(None), "malloc_trim", None):
        trim(0)


def read_vm_mib() -> tuple[float, float]:
    rss = hwm = 0.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return round(rss, 1), round(hwm, 1)


def load_rgba_tensor(path, center_fill=0.0):
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGBA")
    if center_fill > 0.0:
        arr0 = np.asarray(im)
        ys, xs = np.nonzero(arr0[..., 3] > 20)
        if len(ys):
            crop = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
            cw, ch = crop.size
            sc = int(round(1024 * center_fill)) / float(max(cw, ch))
            nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
            canvas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
            canvas.paste(crop.resize((nw, nh), Image.LANCZOS), ((1024 - nw) // 2, (1024 - nh) // 2))
            im = canvas
    elif im.size != (1024, 1024):
        im = im.resize((1024, 1024), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    rgb = arr[..., :3] * arr[..., 3:4]
    return torch.from_numpy(np.concatenate([rgb, arr[..., 3:4]], axis=-1))[None]


class LazyFP16NAF:
    """Holds only tiny DINO patch grids + composites (~12 MB). Computes one view at a time in fp16."""

    def __init__(self, lr_feat, composites, image_size, naf_target, compute_device):
        import torch

        self.lr_feat = lr_feat.detach().cpu().to(torch.float16)
        self.composites = [c.detach().cpu() for c in composites]
        self.image_size = int(image_size)
        self.naf_target = tuple(naf_target)
        self.compute_device = compute_device
        self.n = len(self.composites)
        self._vision_ref = None  # bound only during stage projection

    def __getitem__(self, sel):
        import torch
        from comfy import model_management, utils as cutils
        if isinstance(sel, slice):
            idxs = list(range(*sel.indices(self.n)))
        elif isinstance(sel, int):
            idxs = [sel]
        else:
            idxs = list(sel)

        naf_patcher = self._vision_ref.naf
        model_management.load_model_gpu(naf_patcher)
        inner = naf_patcher.model
        model_dtype = next(inner.parameters()).dtype
        outs = []
        with torch.no_grad():
            for i in idxs:
                img_i = cutils.common_upscale(
                    self.composites[i], self.image_size, self.image_size, "lanczos", "disabled"
                ).to(self.compute_device, model_dtype)
                lr_i = self.lr_feat[i:i + 1].to(self.compute_device, model_dtype)
                # Compute on GPU and store returned view directly in fp16 (half the memory: 2.15 GB max for 1024^2)
                tmp = torch.empty((1, self.lr_feat.shape[1], *self.naf_target), device="cpu", dtype=model_dtype)
                inner(img_i, lr_i, self.naf_target, output=tmp)
                outs.append(tmp.to(torch.float16))
                del tmp, img_i, lr_i
        res = torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]
        del outs
        return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comfy", required=True, type=Path)
    for slot in ("denoiser", "vision", "vae", "texture-vae"):
        ap.add_argument(f"--{slot}", required=True)
    ap.add_argument("--front", required=True, type=Path)
    ap.add_argument("--left", type=Path, default=None)
    ap.add_argument("--back", type=Path, default=None)
    ap.add_argument("--right", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fov", type=float, default=20.0)
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--tex-size", type=int, default=1024)
    ap.add_argument("--faces", type=int, default=64000)
    ap.add_argument("--center-fill", type=float, default=0.0, help="If >0, recenter tight alpha crop to this frame share")
    args = ap.parse_args()
    sys.argv[:] = [sys.argv[0]]
    sys.path.insert(0, str(args.comfy))
    os.chdir(args.comfy)
    import torch
    from step_measure import process_peak

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    import folder_paths
    from comfy import clip_vision, sd, sample as sampling, model_management
    import comfy.utils as cutils
    from comfy_extras import nodes_trellis2, nodes_mesh_postprocess, nodes_custom_sampler, nodes_model_advanced, nodes_save_3d
    _patch_hidden(nodes_trellis2, nodes_mesh_postprocess, nodes_custom_sampler, nodes_save_3d)

    # Patch _naf_upsample to return LazyFP16NAF (~12 MB) instead of eager 25.8 GB FP32 tensors
    def _lazy_naf(naf_model, lr_feat, composites, image_size, naf_target, out_device, compute_device):
        if naf_model is None:
            return None
        return LazyFP16NAF(lr_feat, composites, image_size, naf_target, compute_device)

    nodes_trellis2._naf_upsample = _lazy_naf

    def free_gpu():
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        trim_ram()

    def load_model3d():
        m = sd.load_diffusion_model(args.denoiser)
        m_st = nodes_custom_sampler.CFGOverride.execute(m, 1.0, 0.667, 1.0).result[0]
        m_st = nodes_model_advanced.RescaleCFG().patch(m_st, 0.7)[0]
        m_st = nodes_model_advanced.ModelSamplingSD3().patch(m_st, 5.0)[0]
        m_sh = nodes_custom_sampler.CFGOverride.execute(m, 1.0, 0.769, 1.0).result[0]
        m_sh = nodes_model_advanced.RescaleCFG().patch(m_sh, 0.5)[0]
        return m, m_st, m_sh

    def do_sample(m, pos, neg, lat, offset, cfg, steps, sched="normal"):
        s = (args.seed + offset) % (2**64)
        noise = sampling.prepare_noise(lat["samples"], s)
        out = sampling.sample(m, noise, steps, cfg, "euler", sched, pos, neg, lat["samples"],
                              denoise=1.0, disable_pbar=True, seed=s)
        return dict(lat, samples=out)

    def bind_naf(cond_pos, stage_name, vis_obj):
        pack = cond_pos[0][1].get("proj_feat_pack")
        if pack and stage_name in pack["stages"]:
            fm = pack["stages"][stage_name].get("feature_map_hr")
            if isinstance(fm, LazyFP16NAF):
                fm._vision_ref = vis_obj

    def drop_naf(cond_pos, stage_name):
        pack = cond_pos[0][1].get("proj_feat_pack")
        if pack and stage_name in pack["stages"]:
            pack["stages"][stage_name]["feature_map_hr"] = None

    stages_mem = {}

    # --- STAGE 1: Vision DINOv3 encoding ONLY (1.2 GB weights) ---
    imgs = [load_rgba_tensor(p, args.center_fill) if p else None for p in (args.front, args.left, args.back, args.right)]
    vision = clip_vision.load(args.vision)
    cond_pos, cond_neg = nodes_trellis2.Pixal3DMultiViewConditioning.execute(
        clip_vision_model=vision, fov=args.fov,
        front=imgs[0], left=imgs[1], back=imgs[2], right=imgs[3],
    ).result
    del imgs, vision
    free_gpu()
    stages_mem["after_vision"] = read_vm_mib()

    # --- STAGE 2: Structure sampling (model3d alone) + decode (shape_vae alone) ---
    empty_s = nodes_trellis2.EmptyTrellis2LatentStructure.execute(batch_size=1).result[0]
    m3d, m_struct, m_shape = load_model3d()
    coarse = do_sample(m_struct, cond_pos, cond_neg, empty_s, 0, 7.5, 12, "normal")
    del m3d, m_struct, m_shape, empty_s
    free_gpu()
    stages_mem["after_struct_sample"] = read_vm_mib()

    shape_vae = sd.VAE(sd=cutils.load_torch_file(args.vae))
    vox = nodes_trellis2.VaeDecodeStructureTrellis2.execute(samples=coarse, vae=shape_vae, resolution="32").result[0]
    del shape_vae, coarse
    free_gpu()
    stages_mem["after_struct_decode"] = read_vm_mib()

    # --- STAGE 3: shape_512 lazy 1-view-at-a-time fp16 NAF projection (vision alone) -> sample (model3d alone) ---
    vision = clip_vision.load(args.vision)
    bind_naf(cond_pos, "shape_512", vision)
    s_pos, s_neg, s_lat = nodes_trellis2.Trellis2ShapeStage.execute(positive=cond_pos, negative=cond_neg, voxel=vox).result
    drop_naf(cond_pos, "shape_512")
    del vision, vox
    free_gpu()
    stages_mem["after_shape512_naf"] = read_vm_mib()

    m3d, m_struct, m_shape = load_model3d()
    latent = do_sample(m_shape, s_pos, s_neg, s_lat, 0, 7.5, 12, "normal")
    del m3d, m_struct, m_shape
    free_gpu()
    stages_mem["after_shape512_sample"] = read_vm_mib()

    # --- STAGE 4: shape_1024 upsample (shape_vae + vision NAF, NO model3d!) -> sample (model3d alone) ---
    if args.resolution == 1024:
        shape_vae = sd.VAE(sd=cutils.load_torch_file(args.vae))
        vision = clip_vision.load(args.vision)
        bind_naf(s_pos, "shape_1024", vision)
        u_pos, u_neg, u_lat = nodes_trellis2.Trellis2UpsampleStage.execute(
            positive=s_pos, negative=s_neg, shape_latent=latent, vae=shape_vae, target_resolution=1024
        ).result
        drop_naf(cond_pos, "shape_1024")
        del vision, shape_vae, s_pos, s_neg, s_lat, latent
        free_gpu()
        stages_mem["after_shape1024_naf"] = read_vm_mib()

        m3d, m_struct, m_shape = load_model3d()
        latent = do_sample(m_shape, u_pos, u_neg, u_lat, 0, 7.5, 12, "simple")
        del m3d, m_struct, m_shape, u_pos, u_neg, u_lat
        free_gpu()
        stages_mem["after_shape1024_sample"] = read_vm_mib()
    else:
        del s_pos, s_neg, s_lat

    # --- STAGE 5: tex_1024 lazy 1-view-at-a-time fp16 NAF projection (vision alone) -> sample (model3d alone) ---
    vision = clip_vision.load(args.vision)
    bind_naf(cond_pos, "tex_1024", vision)
    t_pos, t_neg, t_lat = nodes_trellis2.Trellis2TextureStage.execute(
        positive=cond_pos, negative=cond_neg, shape_latent=latent
    ).result
    drop_naf(cond_pos, "tex_1024")
    del vision, cond_pos, cond_neg
    free_gpu()
    stages_mem["after_tex1024_naf"] = read_vm_mib()

    m3d, m_struct, m_shape = load_model3d()
    t_out = do_sample(m3d, t_pos, t_neg, t_lat, 1, 1.0, 12, "normal")
    del m3d, m_struct, m_shape, t_pos, t_neg, t_lat
    free_gpu()
    stages_mem["after_tex1024_sample"] = read_vm_mib()

    # --- STAGE 6: Shape VAE decode -> Texture VAE decode -> CelloCut solid -> UV -> Bake -> Save ---
    shape_vae = sd.VAE(sd=cutils.load_torch_file(args.vae))
    dense_mesh, shape_subdiv = nodes_trellis2.VaeDecodeShapeTrellis.execute(samples=latent, vae=shape_vae).result
    del shape_vae, latent
    free_gpu()
    raw_faces = int(dense_mesh.faces.shape[1])
    stages_mem["after_shape_decode"] = read_vm_mib()

    tex_vae = sd.VAE(sd=cutils.load_torch_file(args.texture_vae))
    voxel_colors = nodes_trellis2.VaeDecodeTextureTrellis.execute(
        samples=t_out, vae=tex_vae, shape_subdivides=shape_subdiv
    ).result[0]
    del tex_vae, t_out, shape_subdiv
    free_gpu()
    stages_mem["after_tex_decode"] = read_vm_mib()

    solid_mesh = nodes_mesh_postprocess.RemeshMesh.execute(
        mesh=dense_mesh, resolution=512,
        sign_mode={"sign_mode": "solid", "fill": 20.0, "qef": False},
        band=1.0, project_back=0.5, fix_poles=False, smooth_iters=2,
        drop_small_components=0.01, precluster_max_verts=20000000
    ).result[0]
    low_mesh = nodes_mesh_postprocess.DecimateMesh.execute(
        mesh=solid_mesh, target_face_count=args.faces,
        placement_mode={"placement_mode": "midpoint"}
    ).result[0]
    del solid_mesh
    trim_ram()
    low_mesh = nodes_mesh_postprocess.MeshSmoothNormals.execute(mesh=low_mesh, crease_angle=180.0).result[0]
    uv_mesh = nodes_mesh_postprocess.UnwrapMesh.execute(
        mesh=low_mesh, segmenter="pec", resolution=args.tex_size, padding=4, weld_distance=1e-7
    ).result[0]
    del low_mesh
    trim_ram()
    base_col, metallic, roughness = nodes_mesh_postprocess.BakeTextureFromVoxel.execute(
        mesh=uv_mesh, voxel_colors=voxel_colors, reference_mesh=dense_mesh, texture_size=args.tex_size
    ).result[:3]
    del dense_mesh, voxel_colors
    trim_ram()
    final_mesh = nodes_mesh_postprocess.ApplyTextureToMesh.execute(
        mesh=uv_mesh, base_color=base_col, metallic=metallic, roughness=roughness
    ).result[0]
    del uv_mesh, base_col, metallic, roughness
    final_mesh = nodes_mesh_postprocess.MeshSmoothNormals.execute(mesh=final_mesh, crease_angle=180.0).result[0]

    folder_paths.set_output_directory(str(args.out))
    nodes_save_3d.SaveGLB.execute(mesh=final_mesh, filename_prefix="model")
    saved, = args.out.glob("model_*.glb")
    saved.rename(args.out / "model.glb")

    rss_end, hwm_end = read_vm_mib()
    ru_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    meta = {
        "lean_mode": True,
        "views": [str(p) for p in (args.front, args.left, args.back, args.right) if p],
        "seed": args.seed,
        "raw_faces": raw_faces,
        "final_faces": int(final_mesh.faces.shape[1]),
        "seconds": round(time.monotonic() - t0, 2),
        "peak_vram_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1),
        "peak_gpu_mib": process_peak(torch),
        "peak_host_vmhwm_mib": hwm_end,
        "peak_host_rumaxrss_mib": ru_mib,
        "stage_rss_hwm_mib": stages_mem,
    }
    (args.out / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[LEAN OK] {args.out.name}: {meta['seconds']}s "
        f"vram={meta['peak_vram_alloc_mib']}/{meta['peak_vram_reserved_mib']} MiB "
        f"host_VmHWM={hwm_end} MiB (ru={ru_mib} MiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
