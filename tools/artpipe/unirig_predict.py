"""Offline UniRig Articulation-XL inference. Run only in the Python of packages/unirig or packages/unirig-cuda.

With `device` cuda in rig.json everything is loaded into memory first. Then the worker prints "ready" and waits for a line
on stdin, so that the caller holds the card only while the model runs."""
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import trimesh
from box import Box
from transformers import OPTConfig

# The pinned UniRig distribution uses relative paths for its tokenizer configs.
sys.path.insert(0, str(Path.cwd()))
from src.data.sampler import SamplerMix, SamplerConfig
from src.model.unirig_ar import UniRigAR
from src.tokenizer.parse import TokenizerConfig, get_tokenizer


def load_model(checkpoint, dest):
    def config(path):
        return Box.from_yaml(filename="configs/" + path + ".yaml")

    tokenizer = get_tokenizer(TokenizerConfig.parse(config("tokenizer/tokenizer_parts_articulationxl_256")))
    settings = config("model/unirig_ar_350m_1024_81920_float32")
    # Construct the OPT-350M architecture locally. All learned parameters come
    # from UniRig. Use PyTorch SDPA in place of the CUDA-only flash_attn wheel.
    OPTConfig(hidden_size=1024, ffn_dim=4096, num_hidden_layers=24,
              num_attention_heads=16).save_pretrained(dest)
    settings.llm["pretrained_model_name_or_path"] = str(dest)
    settings.llm["_attn_implementation"] = "sdpa"
    model = UniRigAR(tokenizer=tokenizer, **settings)
    tensors = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)["state_dict"]
    model.load_state_dict({k.removeprefix("model."): v for k, v in tensors.items()}, strict=True)
    return model.eval()


def draw_on_cpu():
    """Take random numbers from the processor's generator, so a seed gives the same skeleton with and without a card."""
    draw = torch.multinomial

    def multinomial(weights, *args, **options):
        return draw(weights.cpu(), *args, **options).to(weights.device)
    torch.multinomial = multinomial


def predict(dest, checkpoint):
    started = time.monotonic()

    def report(name):
        nonlocal started
        now = time.monotonic()
        print(name, "seconds", round(now - started, 2), file=sys.stderr, flush=True)
        started = now

    job = json.loads((dest / "rig.json").read_text())
    torch.set_num_threads(job["threads"])
    seed = job["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    random.seed(seed)
    # Use the same world axes as UniRig's Blender extractor, including node transforms.
    mesh = trimesh.load_scene(job["input"], allow_remote=False, skip_materials=True).to_geometry()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    center = mesh.bounds.mean(axis=0)
    scale = mesh.extents.max() / 2
    if not scale > 0:
        raise ValueError("Cannot predict joints on a zero size mesh")
    asset = SimpleNamespace(vertices=(mesh.vertices - center) / scale, faces=mesh.faces,
                            vertex_normals=mesh.vertex_normals, face_normals=mesh.face_normals,
                            vertex_groups={})
    sample = SamplerMix(SamplerConfig("mix", 65536, 8192, {})).sample(asset)
    report("Mesh")
    model = load_model(checkpoint, dest)
    points, normals = (torch.tensor(v, dtype=torch.float32) for v in (sample.vertices, sample.normals))
    report("Load")
    cuda = job.get("device") == "cuda"
    if cuda:
        print("ready", flush=True)
        if not sys.stdin.readline():
            raise SystemExit("The caller gave no card")
        started = time.monotonic()
        draw_on_cpu()
        model, points, normals = model.cuda(), points.cuda(), normals.cuda()
        report("Card")
    with torch.inference_mode():
        result = model.generate(points, normals,
                                cls="articulationxl", max_new_tokens=2048, num_beams=15,
                                do_sample=True, top_k=5, top_p=.95,
                                repetition_penalty=3., temperature=1.5)
    report("Model")
    if cuda:
        sys.path.append(str(Path(__file__).resolve().parent))
        from step_measure import process_peak
        if (mib := process_peak(torch)) is not None:
            print("peak", mib, flush=True)
    bones = []
    for i, parent in enumerate(result.parents):
        bones.append({"name": result.names[i], "parent": None if parent is None else int(parent),
                      "head": (result.joints[i] * scale + center).tolist(),
                      "tail": (result.tails[i] * scale + center).tolist()})
    if len(bones) < 2:
        raise ValueError("UniRig returned no articulated skeleton. Try a different seed or template.")
    (dest / "prediction.json").write_text(json.dumps(bones, allow_nan=False))


if __name__ == "__main__":
    predict(*map(Path, sys.argv[1:]))
