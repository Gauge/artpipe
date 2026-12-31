"""One made-up figure goes through steps 2 to 4 as the steps hand it on: grey body, list for the undressing, model.

Only two things are stood in for: the drawing jobs (their pictures are drawn from the figure) and the point finder (it answers with the points of the figure).
The fits only take fewer rounds and nobody looks for skin that cuts itself, so the figure is rough and the limits for likeness are low.
Everything between is the real code, so a changed number of answers, a missing file or a renamed field stops here and not at the first new figure.
It takes five minutes of one core, so the suite leaves it out: python tools/dev/steps_run.py"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np
from PIL import Image
from scipy import ndimage as nd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.basemesh import face, figure as body, parts, run as basemesh, view  # noqa: E402
from capabilities.basemesh.common import POINTS, common  # noqa: E402
from capabilities.charbase import dummy, outline  # noqa: E402
from capabilities.greybody import run as greybody, shape  # noqa: E402
from capabilities.undress import plan as undress  # noqa: E402
import six_steps  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import body_archive  # noqa: E402

ANGLES = ("000", "090", "180", "270")
SIZE = [260, 420]
SHEET = {"distance_m": 5., "height_m": .9, "picture_size": SIZE, "views": {
    str(int(a)): {"focal_pixels": 1000., "axis_column": 130., "middle_row": 210., "tilt_down_degrees": 0, "turn": int(a)} for a in ANGLES}}
PERSON = {"id": "joined", "words": "A grown man", "age": 40, "seed": 7, "style": "painting",
          "layers": [{"id": "robe", "name": "robe", "colour": "#803020", "take_off": {"say": "the robe", "parts": ["robe"], "under": "the bare body"}}]}
POSE = ("upperarm", "lowerarm", "hand", "hand", "hand", "hand", "thigh", "calf", "foot", "foot", "ball")      # landmarks 11 to 32, left and right in turn


class Figure:
    """a plain grown figure that knows where its points are drawn"""

    def __init__(self):
        self.c = c = common()
        shaped, *_ = c.base.shaped(dict(gender=.9, age=.6), {})
        points, joints = dummy.smoother(c.base, dummy.PLAIN)(shaped)[:POINTS], c.base.joints(shaped)[0]
        low, scale = points[:, 1].min(), 1.75 / np.ptp(points[:, 1])
        self.points, self.joints = c.even((points - [0, low, 0]) * scale), (joints - [0, low, 0]) * scale

    def draw(self, folder):
        parts.render([(self.points, self.c.tris, None)], {int(a): view.Camera(SHEET, int(a)) for a in ANGLES}, folder, SIZE)
        out = {a: np.array(Image.open(folder / f"render_{a}.png")) for a in ANGLES}
        down, across = np.mgrid[:SIZE[1], :SIZE[0]]
        for x, y in self.found(0)["face"][468::5]:                   # eyes
            out["000"][np.hypot(across - x, down - y) < 1.5, :3] = 30
        return out

    def found(self, angle):
        camera, names = view.Camera(SHEET, angle), list(self.c.base.joint_names)
        spots = self.c.spots(self.points)
        eyes = [spots[[a, b]].mean(0) for a, b in ((33, 133), (362, 263))]
        marks = np.concatenate([spots[:468], *(np.repeat(e[None], 5, 0) for e in eyes)])      # 468 and 473 are the middles of the pupils
        body = [spots[1]] * 11 + [self.joints[names.index(f"{n}_{s}")] for n in POSE for s in "lr"]
        out = {"hands": [], "body": np.c_[camera(np.array(body))[0], np.zeros(33), np.ones(33)].tolist()}
        return out | ({"face": camera(marks)[0].tolist()} if angle == 0 else {})


@unittest.skipUnless(body_archive.STEPS, body_archive.LONG)
@unittest.skipUnless(body_archive.ARCHIVE, "the body archive is not installed")
class Joined(unittest.TestCase):
    def test_a_new_figure_goes_from_the_sheet_to_its_model(self):
        body_archive.use(self)
        with TemporaryDirectory() as folder:
            self.steps(Path(folder))

    def steps(self, root):
        figure, asked = Figure(), []
        sheet, bare, two, four = root / "1-sheet", root / "3-base", root / "body", root / "4-model"
        for p in (sheet, bare, two, four):
            p.mkdir()
        (root / "character.json").write_text(json.dumps(PERSON))
        for p in (sheet, bare):
            (p / "camera.json").write_text(json.dumps(SHEET))
        for a, picture in figure.draw(bare).items():
            (bare / f"render_{a}.png").unlink()
            Image.fromarray(picture).save(bare / f"cut_{a}.png")
            robe = nd.binary_dilation(picture[..., 3] > 127, iterations=3)
            dressed = np.where((picture[..., 3:] > 127), picture, (128, 48, 32, 255)).astype(np.uint8)
            dressed[..., 3] = robe * 255
            Image.fromarray(dressed).save(sheet / f"cut_{a}.png")
            Image.fromarray(np.where(robe[..., None], dressed[..., :3], 235).astype(np.uint8)).save(sheet / f"view_{a}.png")

        def suits(told, work, seeds):                                # stands in for bodysuit.py and its drawing jobs
            asked.append(told["who"])
            (work / "body").mkdir(parents=True, exist_ok=True)
            for a in ANGLES:
                for name in ("suit", "whole"):
                    Image.open(bare / f"cut_{a}.png").save(work / "body" / f"{name}_{a}.png")
            for a in ("090", "270"):
                Image.new("RGB", SIZE, (0, 0, 255)).save(work / "body" / f"clothes_{a}.png")
            return []

        class Finder:                                                # stands in for the point finder beside ComfyUI
            def __init__(self, folder):
                pass

            def __call__(self, pictures):
                return {y: figure.found(y) for y in pictures}

            def faces(self, pictures):
                raise AssertionError("the model is read by read_model")

        def read_model(fit, points):
            return {y: fit.cameras[y](fit.c.spots(points))[0][:468] for y in fit.found}
        rounds = {name: (getattr(outline.Fit, name), n) for name, n in (("solve", 4), ("refine", 2))}

        def short(name):
            whole, n = rounds[name]
            return lambda fit, *_: whole(fit, n)
        whole_fit, answers = body.fit, []

        def fit(*told):                                              # the long one runs once, step 4 takes the same answer
            if not answers:
                answers.append(whole_fit(*told))
            return answers[0]
        with mock.patch.object(body, "fit", fit), mock.patch.multiple(outline.Fit, solve=short("solve"), refine=short("refine")), mock.patch.multiple(face, ROUNDS=1, FREE=1), \
                mock.patch.object(dummy, "cuts", lambda points, tris: np.empty((0, 2), int)), mock.patch.object(shape, "LEAST", .5), \
                mock.patch.object(greybody, "draw_suits", suits), mock.patch.object(greybody, "code_root", root), mock.patch.object(basemesh, "Finder", Finder), \
                mock.patch.object(face.FaceFit, "read_model", read_model):
            greybody.run({"character": str(root / "character.json"), "sheet": str(sheet), "work": "output/joined"}, two, lambda p: p, None)
            self.assertEqual(asked, ["A grown man"])
            told = undress.figure(PERSON, sheet, two, root / "output/undress")      # what peel.py is given
            self.assertEqual([a for a in ANGLES if not Path(told["body"][a]).is_file()], [])
            drawn = {name: str(bare / f"cut_{a}.png") for name, a in zip(("front", "left", "back", "right"), ANGLES)}
            basemesh.run({"camera": str(bare / "camera.json"), "words": PERSON["words"], "age": PERSON["age"], **drawn}, four, lambda p: p, None)
        with np.load(two / "body.npz") as grey, np.load(four / "model.npz") as model:
            self.assertEqual(len(grey["points"]), int((model["piece"] == 0).sum()))      # both steps speak of the same mesh
        (four / "step.json").write_text(json.dumps({"layout": "hm08-13380"}))
        with mock.patch.multiple(six_steps, OVERLAP=.7, SIZE=tuple(SIZE)):
            six_steps.check_model(root, four)
