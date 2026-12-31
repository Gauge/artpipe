import layer_steps
import part_split


def validate(step):
    part_split.check_step(step)


def weights(step, locks):
    """A body with a pose model also needs the keypoints weights."""
    from capabilities.keypoints import plan
    import part_levels
    subject = part_levels.SUBJECT.get(step.get("body"))
    return plan.weights({"subject": subject}, locks) if subject else []


def vram_mib(step):
    if step.get("parts") or step.get("body"):
        from segment import SAM3_VRAM_MIB

        return SAM3_VRAM_MIB
    if step.get("depth"):
        import layer_depth

        return layer_depth.VRAM_MIB
    return 0


def needs(step):
    import part_levels

    out = {"packages": ["PIL", "numpy", "scipy", "cv2", "onnxruntime"]} if step.get("body") in part_levels.SUBJECT else {}
    if vram_mib(step):
        out["group"] = "cuda"
    return out


def ram_mib(step):
    from segment import SAM3_RAM_MIB

    return SAM3_RAM_MIB if step.get("parts") or step.get("body") else 4096


def extra_loads(step):
    """Model loads after the first: held things, and the clothes of a limb cut too short, are looked for on each person
    on its own. They never overlap, so only time grows."""
    asked = step.get("parts") or step.get("body")
    return (step.get("figures") or 1) if asked and step.get("body") in (None, "person") else 0


def plan_notes(step):
    import part_find

    return [note] if step.get("body") == "person" and (note := part_find.plan_note(step)) else []


def licence(step):
    facts = {}
    # Without a body type the pose still checks people where its weights are installed.
    if step.get("body") in ("person", "robot", "quadruped") or step.get("parts") and not step.get("body"):
        facts["pose"] = {"engine": "dwpose", "license": "Apache-2.0 (DWPose, RTMPose); training data terms are in docs/artpipe/LICENSES.md"}
    if step.get("parts") or step.get("body"):
        facts["find"] = {"engine": "sam3", **layer_steps.LICENCES["find"]["sam3"]}
    if step.get("depth"):
        facts["order"] = {"engine": "depth_anything_v2_small", **layer_steps.LICENCES["order"]["depth_anything_v2_small"]}
    return facts


def route():
    return {"required": ["input"]}


def cache_bypass(step):
    return "Part splitting can use optional pose and depth models and masks beside elements.json."
