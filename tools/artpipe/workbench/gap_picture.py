"""Colours for a gap from a drawn picture: the surroundings go to the picture model, and only the gap is taken back."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

from paths import runtime_home
from workbench import regrow

ROOT = Path(__file__).resolve().parents[3]
LEAST = 768               # shorter side of the picture sent to the model


def art(*words):
    """One ./art command. ARTPIPE_THROUGH can put a wrapper in front of it."""
    line = shlex.split(os.environ.get("ARTPIPE_THROUGH", "")) + [sys.executable, str(ROOT / "art.py"), *words]
    got = subprocess.run(line, cwd=ROOT, capture_output=True, text=True)
    try:
        answer = json.loads(got.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        answer = {"ok": False, "error": (got.stderr or got.stdout)[-300:] or f"{line[0]} gave no answer"}
    if not answer.get("ok"):
        raise RuntimeError(f"the picture for the gap was not drawn: {answer.get('error') or answer}")
    return answer


class Draw:
    """Called with the chart of one hole as the surroundings filled it. Roughness and metal stay as they were continued."""

    def __init__(self, order, number, out, part):
        self.order, self.number, self.folder, self.part = order, number, Path(out) / "gaps", part

    def said(self):
        words = self.order.get("words", {})
        return words.get(str(self.number)) if isinstance(words, dict) else words

    def words(self):
        return self.said() or (f"The same plain surface of the {self.part.replace('_', ' ')} continues here without a break, in the same "
                        "material, colour and grain. Nothing is attached to it.")

    def __call__(self, filled, known, wanted):
        self.folder.mkdir(parents=True, exist_ok=True)
        scale = max(1, LEAST / min(wanted.shape))
        size = tuple(int(round(s * scale / 16)) * 16 for s in wanted.shape[::-1])
        seen = np.where((known | wanted)[..., None], filled[..., :3], np.median(filled[known][:, :3], axis=0))
        picture, mask = self.folder / f"hole_{self.number}.png", self.folder / f"hole_{self.number}_mask.png"
        flat = Image.fromarray(np.rint(np.clip(seen, 0, 1) * 255).astype(np.uint8))
        flat.resize(size, Image.Resampling.LANCZOS).save(picture)
        Image.fromarray((wanted * 255).astype(np.uint8)).resize(size, Image.Resampling.NEAREST).save(mask)
        given = self.order["pictures"].get(self.number)
        if given is None:
            given = self.draw(picture, mask)
        with Image.open(given) as im:
            new = np.asarray(im.convert("RGB").resize(wanted.shape[::-1], Image.Resampling.LANCZOS), float) / 255
        # The model shifts tones a little. Without words of the caller the gap is also no rougher than what is around it.
        out = filled.copy()
        out[wanted, :3] = regrow.meet(new, seen, known, wanted, contrast=not self.said())[wanted]
        return out, f"drawn picture {Path(given).name}" if self.number in self.order["pictures"] else "drawn for this gap"

    def draw(self, picture, mask):
        inside = ROOT / "output" / "gaps"                # the picture model reads files of the project only
        inside.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=inside) as folder:
            sent = [str(shutil.copy(f, folder)) for f in (picture, mask)]
            job = {"steps": [{"id": "gap", "kind": "edit", "engine": "klein", "input": sent[0], "mask": sent[1],
                              "prompt": self.words(), "seed": self.order.get("seed", 0) + self.number}]}
            name = art("plan", json.dumps(job), "--save", f"gap-{Path(folder).name}")
            done = art("run", name.get("job") or f"gap-{Path(folder).name}")
            return Path(shutil.copy(wanted_file(done), self.folder / f"hole_{self.number}_drawn.png"))


def wanted_file(answer):
    """The picture of the finished run's one step."""
    path = (answer.get("results") or {}).get("gap")
    if not path:
        raise RuntimeError(f"the finished run names no picture: {json.dumps(answer)[:300]}")
    return runtime_home / path
