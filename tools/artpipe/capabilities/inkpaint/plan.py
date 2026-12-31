def validate(step):
    if ("key_ink" in step) != ("key_paint" in step) or ("key_ink" not in step and "extract" not in step):
        raise ValueError("supply key_ink and key_paint together or use extract")
    if "extract" in step:
        config = step["extract"]
        if (set(config) - {"ink_min", "paper_tolerance", "gap_px"} or
                any(type(v) is not int for v in config.values()) or
                not 0 <= config.get("paper_tolerance", 0) < config.get("ink_min", 0) <= 255 or
                not 0 <= config.get("gap_px", 0) <= 64):
            raise ValueError("extract needs 0 <= paper_tolerance < ink_min <= 255 and gap_px in 0..64")
    paper = step["paper"]
    if len(paper) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in paper):
        raise ValueError("paper expects three bytes")


def outputs(step):
    if "extract" in step:
        return {leaf: dict(type="image", deliver=True) for leaf in ("tone.png", "corrections.png")}
    return {}


def route():
    return {"required": ["input", "extract or both key_ink and key_paint"]}
