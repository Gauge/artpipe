from pathlib import PurePosixPath

CONDITIONS = {"edit_engine": "The shared ComfyUI draws the views. Plan and Doctor list the selected model files.",
              "cutout_engine": "The selected cutout engine segments the rendered views."}


def dependency_steps(step):
    """The drawing and segmentation that the sheet runner calls as child jobs."""
    return [
        {"kind": "edit", "engine": step.get("edit_engine") or "klein"},
        {"kind": "cutout", "engine": step.get("cutout_engine") or "feynobg"},
    ]


def validate(step):
    path = PurePosixPath(step["work"])
    if (
        len(path.parts) < 2
        or path.parts[0] != "output"
        or ".." in path.parts
        or "\\" in step["work"]
    ):
        raise ValueError("work must be a folder under output/")
