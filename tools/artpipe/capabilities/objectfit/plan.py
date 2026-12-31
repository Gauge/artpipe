"""Plan accessory requirements from locally available object inventories."""
import json
import re

from capabilities.fracture.plan import needs as solid_needs
import shapes
from .character import SURFACE_FORMS, fit_kind

NESTED = {"required_poses": ["str"]}


def validate(step):
    poses = step.get("required_poses", [])
    shapes.check(poses, NESTED["required_poses"], "required_poses")
    if len(set(poses)) != len(poses) or any(not re.fullmatch(r"[a-z0-9_-]{1,48}", pose) for pose in poses):
        raise ValueError("required_poses needs distinct lowercase pose IDs")


def needs(step):
    from paths import Store, code_root, runtime_home
    source = step.get("inventory")
    if not source or str(source).startswith("@") or str(source).startswith("$"):
        return {}
    try:
        path = Store(code_root, runtime_home).local(source)
        data = json.loads(path.read_text())
        rows = data.get("layers", [])
        kinds = {fit_kind(row) for row in rows if isinstance(row, dict)}
    except (ValueError, OSError, AttributeError, TypeError):
        return {}
    wrap = {"rtree"} if "wrap" in kinds else set()
    skimage = {"skimage"} if ("long_hair" in kinds or any(isinstance(row, dict) and row.get("form") == "grown_panel" for row in rows)) else set()
    extra = wrap | skimage
    base = {"PIL", "numpy", "scipy", "trimesh", "cv2"}
    if not kinds - ({"cloth", "wrap"} | SURFACE_FORMS):
        return {"packages": sorted(base | extra)} if extra else {}
    requirement = dict(solid_needs({}))
    if "packages" in requirement:
        requirement["packages"] = sorted(set(requirement["packages"]) | base | extra)
    elif extra:
        requirement["packages"] = sorted(base | extra)
    return requirement
