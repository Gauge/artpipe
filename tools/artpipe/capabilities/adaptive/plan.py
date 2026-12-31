"""Align stems to the shared sample grid."""

from music_grid import Grid, RATE


def outputs(step):
    from audioloop import part_files
    parts = part_files(len(step["stems"])) if "sustain_bars" in step else []
    paths = [f"{role}/{i}.wav" for role in ("stems", "stingers") for i in range(len(step.get(role, [])))]
    return {p: {"type": "audio", "deliver": True} for p in paths + parts}


def timeline(step):
    grid = Grid(step)
    count = len(step["stems"])
    offsets = step.get("offsets", [0] * count)
    frames = grid.bar(step["bars"])
    if len(offsets) != count or any(type(v) != int or v >= frames for v in offsets):
        raise ValueError("Expected one integer offset per stem starting before the end")
    table = dict(version=1, sample_rate=RATE, channels=2, frames=frames, bpm=step["bpm"],
                 meter=step["meter"], bars=step["bars"],
                 stems=[dict(path=f"stems/{i}.wav", offset_applied=v) for i, v in enumerate(offsets)],
                 stingers=[dict(path=f"stingers/{i}.wav") for i in range(len(step.get("stingers", [])))])
    if "sustain_bars" in step:
        bounds = step["sustain_bars"]
        if len(bounds) != 2 or any(type(b) != int for b in bounds) or not 0 < bounds[0] < bounds[1] < step["bars"]:
            raise ValueError("sustain_bars must leave at least one bar each for intro and release")
        table["source_samples"] = [grid.bar(b) for b in bounds]
    return table


def validate(step):
    timeline(step)
