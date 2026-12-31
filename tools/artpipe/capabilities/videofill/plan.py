"""Resolve the VACE 1.3B pins used by guidedvideo."""
import video


def repaint_step(step, *, image="plate.png", mask="missing.png"):
    return {"id": step.get("id", "fill"), "kind": "inpaint", "method": "fill", "engine": "klein",
            "input": str(image), "mask": str(mask), "seed": step.get("seed", 0), "prompt": step.get("prompt", ""),
            "denoise": .95}


def validate(step):
    pad = step["pad"]
    if len(pad) != 4 or any(type(n) is not int or not 0 <= n <= 256 for n in pad):
        raise ValueError("pad must be [left, top, right, bottom] in 0–256 pixels")
    if "mask_input" not in step and not any(pad):
        raise ValueError("Provide a mask or request at least one padded edge")
    if "part" in step and "mask_input" not in step:
        raise ValueError("part selects a mask in segment tracks.json")
    engine = step.get("engine")
    if engine in ("cpu", "still") and (not step.get("reuse_background") or "mask_input" not in step or any(pad)):
        raise ValueError(f"videofill engine={engine} needs a mask and reuse_background=true without padding")
    if "parts" in step:
        parts = step["parts"]
        if ("part" in step or "mask_input" not in step or not parts
                or any(not isinstance(name, str) or not name.strip() for name in parts)
                or len(set(parts)) != len(parts)):
            raise ValueError("parts selects distinct names in segment tracks.json in place of part")


def weights(step, locks):
    if step.get("engine") == "cpu":
        return []
    rows = video.weights(dict(step, engine="vace"), locks)
    if step.get("engine") == "still":
        import model_profiles

        rows += model_profiles.weight_rows(model_profiles.selected([repaint_step(step)]), locks)
    return rows


def needs(step):
    if step.get("engine") == "cpu":
        return {"group": "cpu", "nodes": []}
    if step.get("engine") == "still":
        import registry
        import repaint

        spec = registry.PLUGINS["videofill"]["needs"]
        graph = repaint.preflight_graph(repaint_step(step))
        nodes = list(dict.fromkeys(spec["nodes"] + [node["class_type"] for node in graph.values()]))
        return {"nodes": nodes, "packages": spec["packages"] + ["scipy"]}
    return {}


def vram_mib(step):
    if step.get("engine") == "cpu":
        return 0
    # The manifest records the measured VACE requirement.
    import registry
    vace = registry.PLUGINS["videofill"]["resources"]["vram_mib"]
    if step.get("engine") == "still":
        import model_records

        klein = model_records.vram_baselines().get("klein", {}).get("value")
        return max(vace, klein or 0)
    return vace


def plan_notes(step):
    if "mask_input" not in step or any(step.get("pad", ())):
        return []
    if not step.get("reuse_background"):
        return ["For object removal in a fixed shot, set reuse_background=true and describe only the background in prompt. "
                "Use grow_shadow=true if the edit may extend over a moving shadow."]
    note = "Fixed-shot reuse can recover exposed background. Mask the object and its shadow and describe only the background in prompt."
    if step.get("engine", "auto") == "auto":
        note += (" Only the frames show whether every masked pixel can be recovered, so auto requires VACE"
                 " in case any are missing. Use engine=cpu to stop instead of drawing missing areas.")
    if step.get("grow_shadow"):
        note += (" The edit can extend past the mask to follow a moving shadow. A second dark object that "
                 "enters the shadow can be erased with it: then set grow_shadow=false, which keeps the edit boundary, and mask the shadow yourself.")
    else:
        note += " If the mask misses moving shade, set grow_shadow=true to allow the edit to extend over it."
    if step.get("engine") == "still":
        note += (" This tries one Klein inpaint when the fixed-shot checks pass. If the still fails the rim or "
                 "foreground check, Wan VACE runs afterwards, including any video retries. A shot the fixed-shot "
                 "checks refuse goes straight to VACE. Choose engine=vace to skip the still attempt.")
    return [note]


def accept_file(role, path):
    from video_clip import accept_sequence

    return (role == "mask_input" and path.suffix.lower() == ".json") or accept_sequence(role, path)
