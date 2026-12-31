"""Maps of one material as files, or edited files back into the model."""
import shutil

import glb_maps
import glbcheck
import spatial


def run(step, dest, resolve, render):
    source, out = resolve(step["input"]), dest / "model.glb"
    doc = glbcheck._parse_glb_container(source)[0]
    index = glb_maps.choose(doc, step.get("material"))
    new = {slot: resolve(step[slot]) for slot in glb_maps.SLOTS if step.get(slot)}
    report = {}
    if new:
        report["replaced"] = glb_maps.replace(source, {index: new}, out)[index]
        doc = glbcheck._parse_glb_container(out)[0]
    else:
        shutil.copyfile(source, out)
    rows = glb_maps.read(out)
    maps = rows[index]["maps"]
    size = max((m.size for m in maps.values()), default=(256, 256))
    for slot in glb_maps.SLOTS:
        # A slot without a map gives the flat picture that looks the same, so a chain always finds its file.
        (maps.get(slot) or glb_maps.neutral(doc["materials"][index], slot, size)).save(dest / f"{slot}.png")
    report.update(material=rows[index]["name"], flat=[s for s in glb_maps.SLOTS if s not in maps],
                  materials=[{"name": r["name"], "maps": {k: list(v.size) for k, v in r["maps"].items()},
                              **({"unread": r["unread"]} if r["unread"] else {})} for r in rows])
    spatial.write_json(dest / "maps.json", report)
    return out
