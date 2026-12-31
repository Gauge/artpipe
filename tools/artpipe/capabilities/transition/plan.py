def validate(step):
    if len(step["clips"]) < 2:
        raise ValueError("Supply at least two clips")
