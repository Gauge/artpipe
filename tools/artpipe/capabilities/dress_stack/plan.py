from pathlib import PurePosixPath

CHARACTER_STAGES = ("1-sheet", "2-layers", "3-base", "4-model", "5-rig")


def validate(step):
    path = PurePosixPath(step["work"])
    if (
        len(path.parts) < 2
        or path.parts[0] != "output"
        or ".." in path.parts
        or "\\" in step["work"]
    ):
        raise ValueError("work must be a folder under output/")


def check_inputs(step, inputs):
    if not (character := inputs.path(step["character"])):
        return
    if character.name != "character.json":
        raise ValueError("character must point to character.json in a staged character folder")
    missing = [name for name in CHARACTER_STAGES if not (character.parent / name).is_dir()]
    if missing:
        raise ValueError(f"character folder needs these stage directories before dressing: {', '.join(missing)}")
