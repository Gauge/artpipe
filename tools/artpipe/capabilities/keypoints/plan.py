def install_options():
    return [{"subject": "auto"}, {"engine": "sam3d_body"}]


def weights(step, locks):
    """With subject auto the animal model is optional and the result says when it was absent."""
    if step.get("engine") == "sam3d_body":
        from body_joints import LOCK
        from model_records import lock_rows

        rows = lock_rows(LOCK)
        if not (step.get("box") or step.get("mask")):
            rows.extend(row for row in lock_rows("tools/artpipe/capabilities/segment/install.lock.json")
                        if row["group"] == "sam3")
        return rows
    groups = {"object": (), "animal": ("dwpose", "rtmpose-ap10k")}.get(step.get("subject"), ("dwpose",))
    return [row for row in locks if row["group"] in groups]


def validate(step):
    import keypoints

    engine = step.get("engine", "auto")
    if engine not in keypoints.ENGINES:
        raise ValueError(f"engine must be one of {', '.join(keypoints.ENGINES)}")
    if engine == "sam3d_body" and step.get("subject", "auto") not in ("auto", "person"):
        raise ValueError("sam3d_body estimates human joints; use dwpose for animals or shape anchors")
    if engine == "sam3d_body" and set(step.get("parts") or ()) == {"face"}:
        raise ValueError("sam3d_body has no dense face landmarks; use dwpose for parts=[face]")
    box = step.get("box")
    if box is not None and not (len(box) == 4 and all(isinstance(v, (int, float)) for v in box) and box[0] < box[2] and box[1] < box[3]):
        raise ValueError("box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
    if any(part not in keypoints.PARTS for part in step.get("parts") or ()):
        raise ValueError(f"parts must come from {', '.join(keypoints.PARTS)}")


def route():
    return {"required": ["input"]}


def needs(step):
    return {"group": "cuda"} if step.get("engine") == "sam3d_body" else {}


def vram_mib(step):
    if step.get("engine") != "sam3d_body":
        return 0
    import body_joints
    import segment

    return (body_joints.SAM3D_VRAM_MIB if step.get("mask") or step.get("box") or step.get("layerset") or step.get("elements")
            else max(body_joints.SAM3D_VRAM_MIB, segment.ENGINE_CAPABILITIES["sam3"]["vram_mib"]))


def ram_mib(step):
    if step.get("engine") == "sam3d_body":
        from segment import SAM3_RAM_MIB

        return 4096 if step.get("box") or step.get("mask") or step.get("layerset") or step.get("elements") else SAM3_RAM_MIB
    return 2048


def licence(step):
    if step.get("engine") == "sam3d_body":
        return {"pose": {"engine": "sam3d_body", "license": "SAM License",
                         "commercial_use": "unknown", "commercial_outputs": "unknown",
                         "notes": "Review SAM 3D Body weight and output terms in docs/artpipe/LICENSES.md."}}
    return {}


def missing_model_groups(step):
    if step.get("engine") == "sam3d_body":
        from body_joints import find_comfy_root

        if find_comfy_root() is None:
            yield ("sam3d_body", "ComfyUI SAM 3D Body code is missing",
                   "Use a supported ComfyUI checkout or engine=dwpose.")


def cache_bypass(step):
    if step.get("layerset"):
        return "Layer pivots also depend on the rasters beside the layerset."
    if step.get("subject") != "object":
        return "Figure detection can load optional pose models outside the cache key."
