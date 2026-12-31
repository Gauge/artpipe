from pathlib import PurePosixPath


def validate(step):
    path = PurePosixPath(step["work"])
    if (
        len(path.parts) < 2
        or path.parts[0] != "output"
        or ".." in path.parts
        or "\\" in step["work"]
    ):
        raise ValueError("work must be a folder under output/")
