"""Which pictures of one object belong together."""


def validate(step):
    if not step.get("back") and not step.get("left"):
        raise ValueError("Give back, or left for a flat thing, beside front: one picture does not show an object from all sides.")


def outputs(step):
    names = [f"{light}{view}.png" for light in ("", "light_")[:1 + bool(step.get("lift"))] for view in ("front", "left", "back", "right") if step.get(view)]
    return {name: {"type": "image", "deliver": False} for name in names} | {
        "views.json": {"type": "json", "deliver": True}}
