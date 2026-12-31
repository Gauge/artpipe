"""Cache the painted rest surface before binding or pose-specific cuts."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
import trimesh

from code_key import code_key
from . import stack, wrap_module
from .wrap_module import LayerFit


def signature(*parts):
    def encode(value):
        if isinstance(value, Path):
            with value.open("rb") as stream:
                return {"file": hashlib.file_digest(stream, "sha256").hexdigest()}
        if isinstance(value, np.ndarray):
            return {"shape": value.shape, "type": value.dtype.str,
                    "bytes": hashlib.sha256(np.ascontiguousarray(value)).hexdigest()}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, trimesh.Trimesh):
            return [value.vertices, value.faces]
        raise TypeError(type(value).__name__)

    payload = json.dumps(parts, sort_keys=True, default=encode)
    return hashlib.sha256(payload.encode()).hexdigest()


def save(path, fit):
    mesh = fit.mesh
    fields = dict(points=mesh.vertices, faces=mesh.faces, normals=mesh.vertex_normals,
                  uv=mesh.visual.uv, image=np.asarray(mesh.visual.material.baseColorTexture),
                  report=json.dumps(fit.report, default=lambda x: x.tolist()))
    for name in ("anchors", "openings", "rim", "skirt_sections"):
        if (value := getattr(fit, name)) is not None:
            fields[name] = value
    if fit.support is not None:
        lower, anchors = fit.support
        fields.update(skin=anchors, support=lower.vertices, triangles=lower.faces)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.savez(tmp, **fields)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def restore(path, destination, name):
    with np.load(path, allow_pickle=False) as data:
        image = Image.fromarray(data["image"])
        material = trimesh.visual.material.PBRMaterial(name=f"Wrap texture {name}",
                    baseColorTexture=image, metallicFactor=0., roughnessFactor=.9)
        mesh = trimesh.Trimesh(data["points"], data["faces"], process=False,
                  vertex_normals=data["normals"],
                  visual=trimesh.visual.TextureVisuals(uv=data["uv"], material=material))
        support = None
        if "support" in data:
            support = (trimesh.Trimesh(data["support"], data["triangles"], process=False), data["skin"])
        fit = LayerFit(mesh, data.get("anchors"), data["rim"], data.get("openings"),
                       support, json.loads(str(data["report"])), data.get("skirt_sections"))
        image.save(destination/f"wrap-texture-{name}.png")
        return fit


def surface(fit_layer, form, item, *, cache, rig, poses, seating=(), blender=None, **kwargs):
    """seating lists the lower meshes that kwargs["seat"] rests the garment on, blender the version that unwraps it."""
    if cache is None or item.get("recess_underlay") or item.get("prefit") or not item.get("pictures"):
        return fit_layer(form, item, **kwargs)
    # Include lower surfaces and their anchors. A changed mantle must never
    # evict a shirt, while a changed shirt may alter its mantle.
    sources = {k: v for k, v in item.items() if k not in {"layer", "paint_sources", "sheet_pictures"}}
    if item.get("coverage") == "upper":
        sources["panel_views"] = {a: p for a, p in item.get("sheet_pictures", {}).items()
                                  if a in ("045", "135", "225", "315")}
    for angle, path in item["pictures"].items():
        folder = path.parent.parent if path.parent.name=="_large" else path.parent
        labels = folder.parent/"_work"/"00-dressed"/"labels"/angle
        if (labels/(folder.name+".png")).is_file():
            sources["owners_"+angle] = {p.stem:p for p in labels.glob("*.png")}
        if angle in (item.get("side_panels") or {}) and angle in {"090","270"}:
            sources["overlap_"+angle] = sorted(folder.parent.glob(f"*/seen_{angle}.png"))
            standard = folder/f"object_{angle}.png"
            if standard.is_file():
                sources["registered_"+angle] = standard
        detail = folder / "_large" / f"{angle}.png"
        if detail.is_file():
            sources["detail_" + angle] = detail
    key = signature(code_key(__file__, wrap_module.__file__, stack.__file__), form, sources, rig, poses,
                    [kwargs.get(name) for name in ("body", "study", "camera", "mark", "supports", "lower_wrap")],
                    kwargs["seat"] is not None, seating, blender)
    path = cache / (key + ".npz")
    try:
        fit = restore(path, kwargs["destination"], item["name"])
        hit = True
    except (OSError, ValueError, KeyError, EOFError):
        fit = fit_layer(form, item, **kwargs)
        save(path, fit)
        hit = False
    fit.report["surface_cache"] = dict(key=key, reused=hit)
    return fit
