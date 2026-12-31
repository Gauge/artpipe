"""Option-dependent outputs for `charrig`."""


def outputs(step):
    return {"film.mp4": None} if not step.get("film", True) else {}
