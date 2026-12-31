"""Picture measurements and optional wheel train in one project run."""

import json
from pathlib import Path


def run(step, dest, resolve, render):
    from capabilities.machine.reading import inventory

    dest = Path(dest)
    source = resolve(step["input"])
    if step.get("layout", "discover") == "discover":
        from capabilities.machine.discover import read

        cutout = resolve(step["cutout"]) if step.get("cutout") else None
        proxy = resolve(step["proxy"]) if step.get("proxy") else None
        result = read(source, dest, seed=step.get("seed", 17), cutout=cutout, size_mm=step.get("size_mm"), proxy=proxy)
        if step.get("assemble"):
            from capabilities.machine import works
            faults = result["motion"]["faults"]
            if faults:
                raise ValueError(f"{faults[0]}. Review reading.json, then use ./art describe machine --full")
            machine, notes = works.from_reading(dest/"reading.json")
            (dest/"machine.json").write_text(json.dumps(machine, indent=2)+"\n")
            (dest/"evidence"/"assembly.json").write_text(json.dumps(notes, indent=2)+"\n")
            if step.get("sheet"):
                from capabilities.machine.sheet import sheet
                sheet(machine, dest, dest/"views")
        return dest/"parts.json"
    masks = resolve(step["masks"]) if step.get("masks") else None
    result = inventory(source, dest, step.get("edits"), masks, step.get("names", False))
    if step.get("width_mm"):
        from PIL import Image
        from capabilities.machine import model, parts, train

        with Image.open(source) as im:
            im.save(dest / "front.png")
        draft = train.train(result, step["width_mm"])
        faults = model.faults(draft)
        if faults:
            raise ValueError(f"review measured pivots in pivots.png and edits: {faults[0]}")
        placed, _ = model.settle(draft)
        prepared = parts.prepare(placed, dest)
        (dest / "machine.json").write_text(json.dumps(prepared, indent=2) + "\n")
        if step.get("sheet"):
            from capabilities.machine.sheet import sheet

            sheet(placed, dest, dest / "views")
    return dest / "parts.json"
