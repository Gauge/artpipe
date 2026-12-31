"""Motion from text: features to a pose, BVH file, the figure's size, the 4 bit reader and the sampler. The motion model
is replaced by features of a known motion. The parts that need Torch are skipped where it is missing."""
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

# Two processor threads at most, so that a test run leaves the machine to others. Set before NumPy starts its own.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import registry  # noqa: E402
from capabilities.textmotion import plan, run, skeleton  # noqa: E402

try:
    import torch
    torch.set_num_threads(2)
except ImportError:
    torch = None


def motion(frames=30):
    """Hips [T, 3], world turns [T, 30, 3, 3], contacts: a walk along +X with a bent left arm."""
    t = np.linspace(0, 1, frames)
    hips = np.stack((t * 2, 1 + .05 * np.sin(6 * t), t * 0), 1)
    turns = np.tile(np.eye(3), (frames, 30, 1, 1))
    turns[:] = Rotation.from_euler("y", 90 * t[:, None], degrees=True).as_matrix()[:, None]
    for j in (12, 13, 14, 15):
        turns[:, j] = turns[:, j] @ Rotation.from_euler("zx", np.stack((80 * t, 30 * t), 1), degrees=True).as_matrix()
    contacts = np.zeros((frames, 4), bool)
    contacts[5:10, 0] = True
    return hips, turns, contacts


def features(hips, turns, contacts):
    """What the model would give for this motion. Six value turns are scaled to prove that they are made exact again."""
    x = np.zeros((len(hips), 369))
    smooth = hips * (1, 0, 1) + (.1, 0, -.1)
    x[:, :3] = smooth + (0, .7, 0)
    x[:, 5:95] = (skeleton.places(hips, turns) - smooth[:, None]).reshape(len(hips), -1)
    x[:, 95:275] = (np.concatenate((turns[..., 0], turns[..., 1]), -1) * 1.1).reshape(len(hips), -1)
    x[:, 365:] = np.where(contacts, .9, .1)
    return x


def read_bvh(path):
    """Joint places by name, from the text of the file alone."""
    words = iter(path.read_text().split())
    joints, stack, offsets = [], [], {}
    for w in words:
        if w in ("ROOT", "JOINT"):
            name = next(words)
            joints.append((name, stack[-1] if stack else None))
        elif w == "End":
            next(words)
            name = None
        elif w == "{":
            stack.append(name)
        elif w == "}":
            stack.pop()
        elif w == "OFFSET":
            at = np.array([float(next(words)) for _ in range(3)])
            if name:
                offsets[name] = at
        elif w == "Frames:":
            frames = int(next(words))
        elif w == "Time:":
            seconds = float(next(words))
            break
    rows = np.array([float(w) for w in words]).reshape(frames, -1)
    places, world = {}, {}
    for i, (name, parent) in enumerate(joints):
        turn = Rotation.from_euler("ZXY", rows[:, 3 + 3 * i:6 + 3 * i], degrees=True).as_matrix()
        world[name] = turn if parent is None else world[parent] @ turn
        places[name] = rows[:, :3] if parent is None else places[parent] + world[parent] @ offsets[name]
    return places, seconds


def figure(size=1., hips="hips"):
    """A rig document: floor root, hips, spine and two legs."""
    def node(name, at, *children):
        return {"name": name, "translation": [v * size for v in at], **({"children": list(children)} if children else {})}

    return {"nodes": [node("root", (0, 0, 0), 1), node(hips, (0, .9, 0), 2, 3, 4), node("spine", (0, .2, 0)),
                      node("foot.l", (.1, -.9, 0)), node("foot.r", (-.1, -.9, 0))],
            "scenes": [{"nodes": [0]}], "skins": [{"joints": [0, 1, 2, 3, 4]}]}


class Pose(unittest.TestCase):
    def test_features_give_the_motion_back(self):
        want = motion()
        got = skeleton.decode(features(*want))
        for a, b in zip(want, got):
            np.testing.assert_allclose(a, b, atol=1e-9)
        with self.assertRaises(ValueError):
            skeleton.decode(np.full((4, 369), np.nan))

    def test_bvh_holds_the_same_pose(self):
        hips, turns, _ = motion()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.bvh"
            skeleton.write_bvh(path, hips, turns, 30)
            places, seconds = read_bvh(path)
        self.assertAlmostEqual(seconds, 1 / 30, 6)
        want = skeleton.places(hips, turns)
        named = {name: i for i, (name, _, _) in enumerate(skeleton.JOINTS) if name}
        self.assertEqual(set(places), set(named))
        for name, i in named.items():
            np.testing.assert_allclose(places[name], want[:, i], atol=1e-3, err_msg=name)

    def test_slip_counts_standing_feet_only(self):
        at = np.zeros((10, 30, 3))
        at[:, 24, 0] = np.arange(10) * .01
        stands = np.zeros((10, 4), bool)
        self.assertIsNone(skeleton.slip(at, stands, 30))
        stands[:, 0] = True
        self.assertAlmostEqual(skeleton.slip(at, stands, 30), .3)
        self.assertEqual(run.spans([1, 1, 0, 0, 1]), [[0, 1], [4, 4]])


class Figure(unittest.TestCase):
    def test_hips_by_name_or_by_shape(self):
        for name in ("hips", "mixamorig:Hips", "DEF-pelvis", "bone_1"):
            self.assertAlmostEqual(run.hips_height(figure(.5, name)), .45, msg=name)
        with self.assertRaisesRegex(ValueError, "No hips"):
            run.hips_height({"nodes": [{"name": "a"}], "skins": [{"joints": [0]}]})


class Block(unittest.TestCase):
    def test_refuses_short_or_degenerate_model_motion(self):
        x = features(*motion())
        for values in (x[:0], x[:-1], np.zeros_like(x)):
            with self.subTest(shape=values.shape), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(run, "infer", return_value=values):
                with self.assertRaisesRegex(ValueError, "motion model"):
                    run.run(self.step, Path(tmp), Path, None)

    step = {"kind": "textmotion", "prompt": "A person walks", "seconds": 1, "seed": 3}

    def go(self, **more):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        dest = Path(folder.name)
        with mock.patch.object(run, "infer", return_value=features(*motion())) as model:
            path = run.run({**self.step, **more}, dest, Path, None)
        self.assertEqual(model.call_args[0][0]["frames"], 30)
        return dest, path, json.loads((dest / "motion.json").read_text())

    def test_clip_without_a_figure(self):
        dest, path, report = self.go()
        self.assertTrue(run.measure({}, path)["limbs_mapped"])
        self.assertEqual({p.name for p in dest.iterdir()}, set(registry.PLUGINS["textmotion"]["outputs"]))
        self.assertEqual(report["travel_m"], [2, 0])
        self.assertEqual(report["foot_contacts"], {"LeftFoot": [[5, 9]], "RightFoot": []})

    def test_travel_follows_the_size_of_the_figure(self):
        with mock.patch("glb_animation.skin", return_value=figure(.5)), \
                mock.patch.object(run, "dress", return_value=["LeftArm"]) as dress:
            _, path, report = self.go(rig="figure.glb")
        self.assertAlmostEqual(dress.call_args[0][3], .45)
        self.assertEqual(report["unmapped"], ["LeftArm"])
        self.assertFalse(run.measure({}, path)["limbs_mapped"])

    def test_model_error_reaches_the_user(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run.sys, "executable", "/bin/sh"), \
                self.assertRaisesRegex(RuntimeError, "The motion model stopped: "):
            run.infer(dict(self.step, frames=30), Path(tmp))

    def test_plan(self):
        for prompt in ("...", "a" * 1001):
            with self.assertRaises(ValueError):
                plan.validate(dict(self.step, prompt=prompt))
        self.assertNotIn("animated.glb", plan.outputs(self.step))
        self.assertIn("animated.glb", plan.outputs(dict(self.step, rig="a.glb")))
        import main
        shown = main.plan({"goal": "textmotion", "prompt": "A person walks"})["step_licenses"]["asset"]
        self.assertIn("Built with Meta Llama 3", shown["text"]["notes"])
        self.assertEqual(shown["motion"]["license"], "NVIDIA Open Model License")
        self.assertEqual(plan.needs(dict(device="cpu")), {"group": "cpu"})


@unittest.skipUnless(torch, "needs Torch")
class Model(unittest.TestCase):
    def test_kimodo_warms_both_model_files_on_cuda(self):
        from capabilities.textmotion import denoiser, encoder, infer

        request = dict(device="cuda", prompt="A person walks", frames=30, steps=8, guidance=2, seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            model = home / "models/kimodo"
            with (mock.patch("paths.runtime_home", home), mock.patch("sys.argv", ["infer.py", tmp]),
                  mock.patch("sys.stdin", io.StringIO(json.dumps(request))),
                  mock.patch.dict(sys.modules, {"tokenizers": mock.Mock()}),
                  mock.patch("torch.cuda.is_available", return_value=True),
                  mock.patch("torch.cuda.max_memory_allocated", return_value=0),
                  mock.patch("torch.set_num_threads"),
                  mock.patch("broker_runner.gpu", return_value=nullcontext()) as gpu,
                  mock.patch.object(encoder, "encode", return_value=None) as encode,
                  mock.patch.object(infer, "load"), mock.patch.object(denoiser, "sample", return_value=torch.zeros(1))):
                infer.main()
            self.assertEqual(gpu.call_args.kwargs["warm_weights"],
                             (model / "Llama-3-Kimodo-Q4_K.gguf", model / "model.safetensors"))
            self.assertEqual(encode.call_args.args[1], model / "Llama-3-Kimodo-Q4_K.gguf")

    def test_reader(self):
        from capabilities.textmotion import encoder

        rng = np.random.default_rng(1)
        scales, lows = rng.integers(0, 64, (2, 2, 8))
        values = rng.integers(0, 16, (2, 256))
        blocks = b""
        for s, m, q in zip(scales, lows, values):
            blocks += np.array([.5, .25], "<f2").tobytes()
            for part in (s, m):
                blocks += bytes(int(part[i] | (part[i + 4] >> 4) << 6) for i in range(4))
            blocks += bytes(int((s[i + 4] & 15) | (m[i + 4] & 15) << 4) for i in range(4))
            for k in range(0, 256, 64):
                blocks += bytes(int(q[k + i] | q[k + 32 + i] << 4) for i in range(32))
        want = .5 * np.repeat(scales, 32, 1) * values - .25 * np.repeat(lows, 32, 1)
        name = lambda s: struct.pack("<Q", len(s)) + s.encode()
        head = b"GGUF" + struct.pack("<IQQ", 3, 2, 1) + name("kimodo.heads") + struct.pack("<II", 4, 8)
        head += name("a") + struct.pack("<IQQIQ", 2, 256, 2, 12, 0)
        head += name("b") + struct.pack("<IQIQ", 1, 2, 30, 288)
        half = struct.pack("<2f", 1.5, -2)
        data = head + bytes(-len(head) % 32) + blocks + half[2:4] + half[6:8]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            path.write_bytes(data)
            file = encoder.Gguf(path)
            np.testing.assert_allclose(file.tensor("a").numpy(), want)
            np.testing.assert_allclose(file.tensor("a", rows=[1, 1]).numpy(), want[[1, 1]])
            self.assertEqual(file.tensor("b").tolist(), [1.5, -2])
            path.write_bytes(data[:-2])
            with self.assertRaisesRegex(ValueError, "cut off"):
                encoder.Gguf(path).tensor("b")

    def test_spelling(self):
        from capabilities.textmotion.encoder import tidy

        self.assertEqual(tidy(" - a person  WALKS -"), "A person walks.")
        self.assertEqual(tidy("jump! then sit"), "Jump! Then sit.")

    def test_sampler_reaches_what_the_model_wants(self):
        from capabilities.textmotion import denoiser

        class Wish:
            def __call__(self, x, text, time):
                return text.mean(-1)[:, None, None].expand_as(x)

            def finish(self, x):
                return x

        x = denoiser.sample(Wish(), torch.ones(8), 5, 10, 2., 1)
        self.assertEqual(x.shape, (5, 369))
        np.testing.assert_allclose(x.numpy(), 2, atol=1e-5)  # guidance doubles the way from no text to text
        use, kept = denoiser.schedule(100)
        self.assertEqual((use[0], use[-1], len(use)), (0, 999, 100))
        self.assertTrue(all(a > b for a, b in zip(kept, kept[1:])))

    def test_network_shapes_and_seed(self):
        from capabilities.textmotion import denoiser

        torch.manual_seed(0)
        model = denoiser.Denoiser(text=8, width=16, hidden=16, layers=1, heads=2).eval()
        model.measure({"global_root": (np.zeros(5), np.ones(5)), "local_root": (np.zeros(4), np.ones(4)),
                       "body": (np.zeros(364), np.ones(364))})
        a, b, c = (denoiser.sample(model, torch.ones(8), 6, 3, 2., seed) for seed in (1, 1, 2))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        self.assertTrue(torch.isfinite(a).all())


if __name__ == "__main__":
    unittest.main()
