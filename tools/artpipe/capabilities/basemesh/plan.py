"""What a job must say before any picture is read."""
ANGLES = {"front": 0, "front_left": 45, "left": 90, "back_left": 135, "back": 180, "back_right": 225, "right": 270,
          "front_right": 315}
CLOTHES = {"clothes_left": 90, "clothes_right": 270}
SHEET = {"sheet_front": 0, "sheet_left": 90, "sheet_back": 180, "sheet_right": 270}
EDGES = {"clothes_front": 0, **CLOTHES, "clothes_back": 180}


def validate(step):
    if step["age"] < 18:
        raise ValueError("Bases are made for adults only: age must be 18 or more")
    if not step["words"].strip():
        raise ValueError("Give words that say who the figure is, such as \"A tall woman of forty\"")
    for name in ANGLES:
        if step.get("head_" + name) and not step.get(name):
            raise ValueError(f"head_{name} needs the drawing of the whole figure from the same side in {name}")
    if 0 < sum(bool(step.get(name)) for name in SHEET) < len(SHEET):
        raise ValueError("The camera of the sheet needs all four of " + ", ".join(SHEET))
    if step.get("trunk", "own") != "own":
        raise ValueError("Only trunk=own is supported. Short or big-headed figures with a block trunk need their own step.")
