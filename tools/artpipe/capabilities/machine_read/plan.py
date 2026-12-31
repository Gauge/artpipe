"""Check inventory options without loading the geometry kernel."""

import re

PIVOT = {
    "kind?": "str", "center?": "num[2]", "radius?": "num", "teeth?": "int", "spokes?": "int",
    "material?": "str", "cap_material?": "str", "name?": "str", "peak?": "int", "omit?": "bool",
}
NESTED = {"edits": {"*": PIVOT}}


def validate(step):
    layout = step.get("layout", "discover")
    if layout == "discover":
        if any(step.get(k) for k in ("width_mm", "names", "edits", "masks")):
            raise ValueError("discover takes a front, optional cutout and size_mm, see ./art describe machine_read --full")
        if (step.get("proxy") or step.get("assemble")) and not step.get("size_mm"):
            raise ValueError("give size_mm for the full visible height, see ./art describe machine_read --full")
        if step.get("sheet") and not step.get("assemble"):
            raise ValueError("sheet needs assemble=true, see ./art describe machine_read --full")
        return
    if step.get("cutout"):
        raise ValueError("separate cutout needs layout=discover, see ./art describe machine_read --full")
    if step.get("proxy") or step.get("size_mm") or step.get("assemble"):
        raise ValueError("use discover for proxy or size_mm, see ./art describe machine_read --full")
    if step.get("sheet") and not step.get("width_mm"):
        raise ValueError("sheet needs the built geometry, give width_mm for scale")
    for key, edit in step.get("edits", {}).items():
        if not re.fullmatch("[a-z][a-z0-9_]*", key):
            raise ValueError("use a lower-case pivot ID such as p000")
        if edit.get("radius", 1) <= 0 or edit.get("teeth", 6) < 6 or edit.get("teeth", 6) > 720:
            raise ValueError(f"{key}: give a positive radius and 6 to 720 teeth")
        if edit.get("spokes", 0) not in (0, *range(2, 97)):
            raise ValueError(f"{key}: set spokes to zero or 2 to 96")


def needs(step):
    if not any(step.get(k) for k in ("width_mm", "sheet", "assemble", "proxy")):
        return {}
    from capabilities.fracture.plan import needs as kernel
    return dict(kernel(step), packages=["numpy", "scipy", "PIL", "cv2", "trimesh"])


def vram_mib(step):
    if step.get("layout", "discover") == "discover":
        from segment import ENGINE_CAPABILITIES
        return ENGINE_CAPABILITIES["sam3"]["vram_mib"]
    return 0


def missing_model_groups(step):
    if step.get("layout", "discover") == "discover":
        from capabilities.segment.plan import absent
        from segment import sam2_folder_name
        yield from absent([sam2_folder_name("small")], "Check the small model with ./art route segment")


def outputs(step):
    outputs = {"parts.json": {"type": "json", "deliver": True},
               "pivots.png": {"type": "image", "deliver": True},
               "subject.png": {"type": "image", "deliver": False},
               "masks": {"type": "directory", "deliver": True}}
    if step.get("layout", "discover") == "discover":
        del outputs["pivots.png"]
        outputs.update({"numbered.png": {"type": "image", "deliver": True},
                        "unassigned.png": {"type": "image", "deliver": True},
                        "front.png": {"type": "image", "deliver": False},
                        "evidence": {"type": "directory", "deliver": False}})
        if step.get("size_mm"):
            outputs["reading.json"] = {"type": "json", "deliver": True}
        if step.get("proxy"):
            outputs["registration.png"] = {"type": "image", "deliver": True}
            outputs["depth.json"] = {"type": "json", "deliver": True}
            outputs["camera.json"] = {"type": "json", "deliver": True}
            outputs["fitted.png"] = {"type": "image", "deliver": True}
            outputs["fits.json"] = {"type": "json", "deliver": True}
            outputs["positions.json"] = {"type": "json", "deliver": True}
        if step.get("assemble"):
            outputs["machine.json"] = {"type": "json", "deliver": True}
        if step.get("sheet"):
            outputs["views"] = {"type": "directory", "deliver": True}
        return outputs
    if step.get("width_mm"):
        outputs.update({"machine.json": {"type": "json", "deliver": True},
                        "front.png": {"type": "image", "deliver": False},
                        "parts": {"type": "directory", "deliver": True}})
    if step.get("sheet"):
        outputs["views"] = {"type": "directory", "deliver": True}
    return outputs
