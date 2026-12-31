"""Planning hooks for videoexport."""
import vid2sheet


def accept_file(role, path):
    ext = path.suffix.lower()
    if role == "input" and ext == ".json":
        import contract
        vid2sheet.read_sequence(path, image_header=contract._image_header)
        return True
    if role == "subtitles" and ext in (".vtt", ".srt"):
        return True
    return False


def outputs(step):
    if step.get("webm"):
        return {"video.webm": {"type": "video", "deliver": True}}
    return {}


def validate(step):
    for key in ("width", "height"):
        val = step.get(key)
        if val is not None and val % 2 != 0:
            raise ValueError(f"{key} must be an even integer for YUV420p encoding")
