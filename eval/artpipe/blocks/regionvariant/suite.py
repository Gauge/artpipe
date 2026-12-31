"""Region variant bench, CPU part (exact rule): the block's own work and its checks, with a known right answer.

`states.pair` draws a picture in two states. The renderer is replaced by one that returns the second state's crop
with a known shift, colour offset and JPEG noise, as an instruction-edit engine does. The block must undo that:
the composite is compared with the second state, and the measured checks must tell a good result from a planted one.
What a model draws has no single right answer; the engines are compared on real pictures by `compare.py`.
"""

from __future__ import annotations

from functools import lru_cache
import io
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT / "tools/artpipe")]

import region_variant as rv  # noqa: E402
import states  # noqa: E402

BLOCK = "regionvariant"
CODE = ("tools/artpipe/region_variant.py", "tools/artpipe/repaint.py", "tools/artpipe/compose.py")
RULE = {"kind": "exact"}
PARALLEL = True
LIMITS = {"outside_changed": 0, "recomposite_max": 1, "residual_px": 0.35, "spill": 0.02, "state_de": 4.0}
DISTORT = {"aligned": (0, 0, 0), "shifted": (3, -2, 5), "subpixel": (0.6, 1.4, -4)}
# plant -> the check that must catch it
PLANTS = {"leak": "outside_changed", "wrong_part": "recomposite_max", "unregistered": "residual_px",
          "no_room": "spill", "old_state": "state_de"}
VARIABLES = [
    {"name": "group", "values": ["scenery", "objects", "clothing", "animals", "faces"],
     "why": "the block must not depend on the subject"},
    {"name": "style", "values": list(states.STYLES.values()), "why": "texture and outlines change registration and edges"},
    {"name": "distort", "values": list(DISTORT), "why": "instruction edits shift and tint the crop they redraw"},
]


def items(cases, ctx):
    for subject, spec in states.SUBJECTS.items():
        for style, label in states.STYLES.items():
            base = {"case": f"states/{subject}_{style}", "engine": "cpu"}
            # Drawn cases are not on disk; the harness reads style and subject for its groups from here.
            ctx["cases"].setdefault(base["case"], {"id": base["case"], "style": label, "subject": spec[0], "set": "states"})
            for distort in DISTORT:
                yield {**base, "variant": distort, "expect": "pass", "params": {"subject": subject, "style": style, "distort": distort},
                       "vars": {"group": spec[0], "style": label, "distort": distort}}
            for plant, target in PLANTS.items():
                if plant == "no_room" and subject not in states.ROOM:
                    continue
                yield {**base, "variant": f"plant_{plant}", "expect": "fail", "targets": target,
                       "params": {"subject": subject, "style": style, "distort": "shifted" if plant == "unregistered" else "aligned",
                                  "plant": plant}, "vars": {"group": spec[0], "style": label, "distort": "aligned"}}


def distorted(rgb, dx, dy, tint):
    import cv2
    import numpy as np
    from PIL import Image

    m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    out = cv2.warpAffine(rgb, m, rgb.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    buf = io.BytesIO()
    Image.fromarray(np.clip(out.astype(int) + tint, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=92, subsampling=0)
    return np.asarray(Image.open(buf).convert("RGB"))


@lru_cache(maxsize=8)
def variant(subject, style, distort, plant):
    """One run of the block with the stand-in renderer: (checks, composite, part, region)."""
    import unittest.mock as mock
    import numpy as np
    from PIL import Image
    import repaint

    first, second, mask = states.pair(subject, style)
    drawn = first if plant == "old_state" else second
    grow = 0 if plant == "no_room" else states.ROOM.get(subject, 0)
    with tempfile.TemporaryDirectory(prefix="regionvariant-") as tmp:
        tmp = Path(tmp)
        Image.fromarray(first).save(tmp / "in.png")
        Image.fromarray(mask).save(tmp / "mask.png")
        (tmp / "out").mkdir()
        find = lambda p: tmp / p  # noqa: E731
        job = {"input": "in.png", "mask": "mask.png", "grow": grow, "prompt": "x", "id": "v"}
        region = rv.region_masks(job, find, states.SIZE, tmp)[1]
        x0, y0, x1, y1 = repaint.box(Image.fromarray(region.astype(np.uint8) * 255), 0.5)

        def render(graph):
            Image.fromarray(distorted(drawn[y0:y1, x0:x1], *DISTORT[distort])).save(tmp / "raw.png")
            return tmp / "raw.png"

        real = rv.register
        fake = (lambda raw, src, reg, apply=True: real(raw, src, reg, apply=False)) if plant == "unregistered" else real
        with mock.patch.object(rv, "register", fake):
            path = rv.run_variants(job, tmp / "out", find, render)
        row = json.loads(path.read_text())["variants"][0]
        comp = np.asarray(Image.open(tmp / "out" / row["composite"]).convert("RGB"))
        part = np.asarray(Image.open(tmp / "out" / row["part"]))
    return row["checks"], comp, part, region


def run(item, ctx):
    import numpy as np

    par, plant = item["params"], item["params"].get("plant")
    first, second, _ = states.pair(par["subject"], par["style"])
    in_block = plant if plant in ("unregistered", "no_room", "old_state") else None
    checks, comp, part, region = variant(par["subject"], par["style"], par["distort"], in_block)
    if plant == "leak":                       # these two damage a finished result
        comp = comp.copy()
        comp[4:12, 4:12] = 255 - comp[4:12, 4:12]
    if plant == "wrong_part":
        part = np.roll(part, 2, 1)
    core = part[..., 3] == 255
    values = {
        "outside_changed": int((comp[~region] != first[~region]).any(1).sum()),
        "recomposite_max": int(np.abs(rv.over(part, first).astype(int) - comp.astype(int)).max()),
        "residual_px": checks["registration"].get("residual_px"),
        "spill": checks["boundary"]["spill"],
        "state_de": round(float(rv.difference(comp, second)[core & (rv.difference(first, second) > 2)].mean()), 3),
    }
    return {"checks": [{"name": k, "value": v, "op": "<=", "limit": LIMITS[k]} for k, v in values.items()],
            "facts": {"shift_px": checks["registration"].get("shift_px"), "touch": checks["boundary"]["touch"],
                      "changed_share": checks["changed_share"], "seam_band": checks["seam_band"],
                      "method": checks["registration"].get("method")}}
