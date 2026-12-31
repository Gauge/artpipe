"""Check the alternative input forms before running the light split."""


def validate(step):
    if ("input" in step) == ("layerset" in step):
        raise ValueError("supply either input (picture) or layerset")


def pick(whole):
    """The engine `auto` stands for, and why. Only the picture decides, never what is installed. `whole`: it fills its
    canvas, None when it is not made yet."""
    if whole is False:
        return "cpu", "separate layers or a cut-out: the processor splits them"
    return "marigold", ("the picture fills its canvas" if whole else "the picture is not made yet and may fill its canvas")


def picked(step):
    """(engine, why) of a step."""
    engine = step.get("engine", "auto")
    if engine != "auto":
        return engine, "named in the step"
    if "input" not in step:
        return pick(False)
    try:
        import layer_steps
        from light_split import backdrop_like
        from paths import code_root

        return pick(bool(backdrop_like(layer_steps.load_source(code_root / step["input"])[..., 3] > 0)))
    except (ImportError, OSError, ValueError):
        return pick(None)


def chosen(step):
    return picked(step)[0]


def missing_model_groups(step):
    """What Marigold lacks here. The run stops on it before any work."""
    if chosen(step) != "marigold":
        return
    import light_models

    why = picked(step)[1]
    lacks = []
    for name in light_models.MODELS:
        try:
            light_models.model_dir(name)
        except FileNotFoundError as exc:
            lacks.append(str(exc))
    if light_models.diffusers_python() is None:
        lacks.append("no Python with Diffusers' Marigold pipelines was found")
    if lacks:       # one lock group brings all of it
        yield "marigold", f"Marigold splits this picture ({why}), but {'; '.join(lacks)}", "Name engine=cpu, or install it."


def needs(step):
    if chosen(step) != "marigold":
        return {}
    return {"group": "cuda", "packages": ["PIL", "numpy", "scipy", "cv2", "torch", "transformers"]}


def licence(step):
    engine, why = picked(step)
    if engine == "cpu":
        return {"light": {"engine": "cpu", "license": "builtin", "chosen": why}}
    return {"light": {"engine": "marigold", "chosen": why, "license": "CreativeML Open RAIL++-M",
                      "commercial_use": "conditional", "commercial_outputs": "conditional",
                      "notes": "The licence forbids the uses it lists, and that condition passes on to anyone who gets the "
                               "outputs. Engine cpu has no such condition. See LICENSES.md."}}


def route():
    return {"required": ["input or layerset"]}
