import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from capabilities.loraprep import caption

VISION_POINTS = [
    [-1.95469165, -1.29933763, -0.61083853, -1.94468784, -0.59048319],
    [0.22393528, -1.31126881, 0.64356077, 0.30167690, 0.66795540],
    [-1.95598710, -1.18458819, -0.52943957, -1.94596422, -0.50891387],
    [0.22276919, -0.27850083, 1.33894849, 0.30063242, 1.36392903],
]
CACHE_POINTS = [0.08695063, -0.43066973, -0.09617495]
DECODE_POINTS = [-0.81770696, -1.81020918, 0.38145384, -0.16398502, 0.35417659, -1.02307400]


class PreparationTests(unittest.TestCase):
    def test_supplied_captions_remove_the_caption_model_and_tokenizer_from_preflight(self):
        import main
        import steer

        locks = main.locks()
        step = {"kind": "loraprep", "id": "prep", "images": ["$image"],
                "rights": [{"approved": True, "license": "CC0-1.0", "consent": "Synthetic fixture"}]}
        generated = steer.dependencies([step], locks)
        supplied = steer.dependencies([step | {"captions": ["blue robot"]}], locks)
        self.assertTrue(any(row["group"] == "smolvlm" for row in generated["files"]))
        self.assertIn("tokenizers", generated["packages"])
        self.assertEqual(supplied["files"], [])
        self.assertNotIn("tokenizers", supplied["packages"])

    def test_grey16_preserves_midtones(self):
        from capabilities.loraprep.run import prepare

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gradient.png"
            Image.fromarray(np.array([[64, 128, 192]], dtype=np.uint16) * 257).save(path)
            image, _ = prepare(path, {"matte": [0, 0, 0], "anchor": [.5, .5]})
            self.assertEqual(np.asarray(image)[0, :, 0].tolist(), [64, 128, 192])

    def test_captioner_loads_the_pinned_model_configuration(self):
        from capabilities.loraprep import run

        with patch("capabilities.loraprep.caption.load", return_value=object()) as load:
            self.assertIs(run.captioner({"prompt": "Describe the fixture", "max_tokens": 12}), load.return_value)
        load.assert_called_once_with(run.runtime_home / "models/smolvlm", "Describe the fixture", 12)

    def test_bucket_tiebreak_and_thin_crops_preserve_geometry(self):
        from PIL import Image
        from capabilities.loraprep import run

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "subject.png"
            for size, buckets, expected in (
                ((12, 5), [[5, 8], [6, 3], [14, 7]], {"crop": [2, 0, 12, 5], "bucket": [14, 7]}),
                ((12, 5), [[10, 5], [12, 6]], {"crop": [2, 0, 12, 5], "bucket": [10, 5]}),
                ((20, 2), [[1, 10]], {"crop": [19, 0, 20, 2], "bucket": [1, 10]}),
                ((2, 20), [[10, 1]], {"crop": [0, 19, 2, 20], "bucket": [10, 1]}),
            ):
                with self.subTest(size=size):
                    Image.new("RGB", size, (11, 27, 77)).save(path)
                    crop, geometry = run.prepare(path, {"matte": [0, 0, 0], "anchor": [1, 1], "buckets": buckets})
                    self.assertEqual(geometry, dict(expected, size=list(size)))
                    self.assertEqual(crop.size, tuple(expected["bucket"]))
                    self.assertEqual(crop.getpixel((0, 0)), (11, 27, 77))

    def test_provenance_rejects_incomplete_inputs_before_writing_indexes(self):
        from PIL import Image
        from capabilities.loraprep import run
        from step_cache import sha

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "source.png"
            Image.new("RGB", (3, 2), (17, 41, 89)).save(image)
            rights = {"approved": True, "license": "CC0-1.0", "consent": "Synthetic fixture"}
            step = {"images": ["source.png"], "rights": [dict(rights, sha256=sha(image))],
                    "seed": 1, "base": "klein", "anchor": [0, 0], "matte": [0, 0, 0],
                    "captions": ["source"], "holdout": 0}
            for i, (changes, message) in enumerate((
                ({"rights": []}, r"zip\(\) argument 2 is shorter"),
                ({"rights": [dict(rights, sha256="0" * 64)]}, "^Source 0 differs from approved SHA-256$"),
                ({"holdout": 1}, "^holdout must leave at least one unique training image$"),
                ({"captions": [" "]}, "^Empty caption for source 0$"),
            )):
                dest = root / str(i)
                dest.mkdir()
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                    run.run(dict(step, **changes), dest, root.joinpath, None)
                self.assertFalse((dest / "dataset.json").exists())

    def test_plan_checks_rights_order_and_image_settings(self):
        from capabilities.loraprep import plan

        approved = {"approved": True, "license": "CC0-1.0", "consent": "Synthetic fixture"}
        step = {"images": ["$image"], "rights": [approved], "buckets": [[1, 1], [32, 16]],
                "anchor": [0, 1], "matte": [0, 127, 255], "captions": ["A lantern"]}
        plan.validate(step)
        rights = r"^rights\[0\] needs approved=true, license and consent$"
        buckets = r"^buckets must contain positive \[width,height\] pairs$"
        anchor = "^anchor needs two fractions$"
        matte = "^matte needs three RGB bytes$"
        for change, diagnostic in (
            ({"rights": []}, "^Supply rights for each image in order$"),
            ({"rights": [None]}, rights),
            ({"rights": [{**approved, "approved": False}]}, rights),
            ({"rights": [{**approved, "consent": " "}]}, rights),
            ({"buckets": []}, buckets), ({"buckets": [[0, 1]]}, buckets),
            ({"buckets": [(1, 2)]}, buckets), ({"buckets": [[2]]}, buckets),
            ({"buckets": [[True, 4]]}, buckets),
            ({"anchor": [0]}, anchor), ({"anchor": [0, 1.5]}, anchor),
            ({"anchor": [False, 0]}, anchor), ({"matte": [0, 1]}, matte),
            ({"matte": [1, 2, 256]}, matte), ({"matte": [False, 0, 1]}, matte),
            ({"captions": ["  "]}, "^captions needs one nonempty caption per image$"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, diagnostic):
                plan.validate({**step, **change})

    def test_approval_crop_and_split(self):
        from PIL import Image
        from capabilities.loraprep import plan, run

        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            dest = Path(d)
            files = []
            for i, level in enumerate((8, 8, 10, 250)):
                p = dest / f"{i}.png"
                Image.new("RGBA", (12, 5), (level,)*3 + (255,)).save(p)
                files.append(str(p))
            job = dict(images=files, rights=[dict(approved=True, license="test", consent="n/a")]*4,
                       seed=42, buckets=[[4,4],[8,4]], anchor=[1,0], matte=[255]*3, base="test",
                       duplicate_mae=2, holdout=1)
            with self.assertRaises(ValueError):
                plan.validate({**job, "rights": [{}]*4})
            plan.validate(job)
            resize = Image.Image.resize
            thumbnail_sizes = []

            def record_resize(image, size, *args, **kwargs):
                if size != (8, 4):
                    thumbnail_sizes.append(size)
                return resize(image, size, *args, **kwargs)

            with patch.object(run, "captioner", return_value=lambda im: "test"), \
                    patch.object(Image.Image, "resize", record_resize):
                config = json.loads(run.run(job, dest, Path, None).read_text())
            self.assertEqual(thumbnail_sizes, [(32, 32)] * 3)
            rows = json.loads((dest / "rights.json").read_text())
            blank = dest / "blank.png"
            Image.new("RGBA", (13,7)).save(blank)
            with self.assertRaisesRegex(ValueError, "transparent"):
                run.prepare(blank, job)
            self.assertEqual(rows[0]["crop"], [2,0,12,5])
            self.assertEqual([r.get("duplicate_of") for r in rows], [None,0,0,None])
            self.assertEqual(rows[2]["mae"], 2.0)
            self.assertEqual(set(config["splits"]), {"train", "validation"})
            for i in (0, 3):
                self.assertEqual((dest / rows[i]["image"]).with_suffix(".txt").read_text(), "test\n")
            self.assertEqual((dest / "rights.json").read_text(), json.dumps(rows, indent=2))
            self.assertEqual((dest / "dataset.json").read_text(), json.dumps(config, indent=2))
            self.assertEqual(config, {
                "base": "test", "seed": 42, "caption_model": "smolvlm", "buckets": [[8, 4]],
                "rights": "rights.json", "splits": {
                    split: {"index": f"samples/{split}/metadata.jsonl", "count": 1}
                    for split in ("train", "validation")
                },
            })

    def test_supplied_captions_skip_the_captioner(self):
        from PIL import Image
        from unittest.mock import patch
        from capabilities.loraprep import plan, run

        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            dest = Path(d)
            files = []
            for i in range(2):
                p = dest / f"{i}.png"
                Image.new("RGB", (8, 8), (100 * i,) * 3).save(p)
                files.append(str(p))
            job = dict(images=files, rights=[dict(approved=True, license="test", consent="n/a")] * 2,
                       seed=1, anchor=[0.5, 0.5], matte=[255] * 3, base="test", holdout=0,
                       captions=["front view", "back view "])
            with self.assertRaisesRegex(ValueError, "caption"):
                plan.validate({**job, "captions": ["one"]})
            plan.validate(job)
            with patch.object(run, "captioner", side_effect=AssertionError("captioner loaded")):
                config = json.loads(run.run(job, dest, Path, None).read_text())
            self.assertEqual(config["caption_model"], "supplied")
            texts = [json.loads(line)["text"] for line in (dest / "samples/train/metadata.jsonl").read_text().splitlines()]
            self.assertEqual(texts, ["front view", "back view"])


class CaptionTests(unittest.TestCase):
    def test_reads_bfloat16_tensors_including_nonzero_offsets(self):
        header = {
            "__metadata__": {"format": "pt"},
            "first": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
            "second": {"dtype": "BF16", "shape": [2], "data_offsets": [8, 12]},
        }
        blob = struct.pack("<6H", 0x3F80, 0xBF80, 0x3F00, 0x4000, 0xC020, 0x0000)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.safetensors"

            def save():
                encoded = json.dumps(header).encode()
                path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + blob)

            save()
            actual = caption.weights(path)
            self.assertEqual(set(actual), {"first", "second"})
            self.assertEqual(actual["first"].dtype, np.dtype("float32"))
            np.testing.assert_array_equal(actual["first"], [[1., -1.], [.5, 2.]])
            np.testing.assert_array_equal(actual["second"], [-2.5, 0.])
            header["second"]["dtype"] = "F16"
            save()
            with self.assertRaisesRegex(ValueError, "Expected BF16 SmolVLM weights"):
                caption.weights(path)

    def test_linear_with_and_without_bias(self):
        weights = {"proj.weight": np.array([[1, 2], [3, 4]]), "proj.bias": np.array([5, -6])}
        inputs = np.array([[2, 3], [-1, 5]])
        np.testing.assert_array_equal(caption.linear(weights, "proj", inputs), [[13, 12], [14, 11]])
        del weights["proj.bias"]
        np.testing.assert_array_equal(caption.linear(weights, "proj", inputs), [[8, 18], [9, 17]])

    def test_attention_scales_logits_masks_future_keys_and_preserves_head_order(self):
        shape = (2, 2, 4)
        q = np.zeros(shape)
        k = np.zeros(shape)
        v = np.arange(16, dtype=float).reshape(shape)
        q[:, :, 0] = [[8, 16], [16, -8]]
        k[:, 1, 0] = 1
        differences = np.array([[1, 2], [2, -1]])
        fractions = 1 / (1 + np.exp(-differences))
        expected = v[:, :1] + fractions[..., None] * 4
        unmasked = expected.transpose(1, 0, 2).reshape(2, 8)
        np.testing.assert_allclose(caption.attention(q, k, v), unmasked)
        unmasked[0] = [0, 1, 2, 3, 8, 9, 10, 11]
        np.testing.assert_allclose(caption.attention(q, k, v, causal=True), unmasked)
        np.testing.assert_allclose(caption.attention(q[:, :1], k, v, causal=True),
                                   expected[:, :1].transpose(1, 0, 2).reshape(1, 8))
        with np.errstate(over="ignore", invalid="ignore"):
            np.testing.assert_array_equal(caption.attention(q * 1000, k, v),
                                          [[4, 5, 6, 7, 12, 13, 14, 15], [4, 5, 6, 7, 8, 9, 10, 11]])

    def test_vision_projects_patches_and_preserves_spatial_token_order(self):
        root = "model.vision_model."
        weights = {}
        kernel = np.zeros((768, 768), np.float32)
        kernel[0, 0] = 1
        kernel[1, 256] = .5
        weights[root + "embeddings.patch_embedding.weight"] = kernel
        weights[root + "embeddings.patch_embedding.bias"] = np.linspace(-.4, .3, 768, dtype=np.float32)
        row, col = np.indices((32, 32))
        positions = np.zeros((1024, 768), np.float32)
        positions[:, 2] = (row.ravel() + 2 * col.ravel()) / 71
        weights[root + "embeddings.position_embedding.weight"] = positions
        for stage in [root + f"encoder.layers.{i}.layer_norm{n}" for i in range(12) for n in (1, 2)] + [root + "post_layernorm"]:
            weights[stage + ".weight"] = np.linspace(.5, 1.5, 768, dtype=np.float32)
            weights[stage + ".bias"] = np.linspace(.01, .08, 768, dtype=np.float32)

        def linear(_weights, name, values):
            if name == "model.connector.modality_projection.proj":
                self.assertEqual(values.shape, (64, 12288))
                return values[:, [0, 1, 2, 768, 768 * 4 + 2]]
            part = name.split(".")
            index = int(part[4])
            self.assertEqual(part[:4], ["model", "vision_model", "encoder", "layers"])
            tail = ".".join(part[5:])
            if tail in {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}:
                self.assertEqual(values.shape, (1024, 768))
                return values * (0.1 + index / 100)
            if tail == "self_attn.out_proj":
                return values * .07
            if tail == "mlp.fc1":
                return values[:, :3] * .7 + .2
            self.assertEqual(tail, "mlp.fc2")
            output = np.zeros((1024, 768), np.float32)
            output[:, :3] = values * .02
            return output

        def attention(q, k, v):
            self.assertEqual(q.shape, (12, 1024, 64))
            self.assertEqual(k.shape, q.shape)
            return (q + k + v).transpose(1, 0, 2).reshape(1024, 768)

        y, x = np.indices((17, 21))
        source = Image.fromarray(np.stack([x * 11, y * 13, (x + y) * 7], axis=-1).astype(np.uint8))
        with patch.object(caption, "linear", side_effect=linear), patch.object(caption, "attention", side_effect=attention) as blocks:
            actual = caption.vision(weights, source)
        self.assertEqual(blocks.call_count, 12)
        self.assertEqual(actual.shape, (64, 5))
        np.testing.assert_allclose(actual[[0, 7, 8, 63]], VISION_POINTS, atol=2e-6)
        weights[root + "embeddings.patch_embedding.weight"] = np.zeros_like(kernel)
        weights[root + "embeddings.patch_embedding.bias"] = np.zeros(768, np.float32)
        weights[root + "embeddings.position_embedding.weight"] = np.zeros_like(positions)
        with (
            patch.object(caption, "linear", side_effect=linear),
            patch.object(caption, "attention", side_effect=attention),
            np.errstate(invalid="ignore"),
        ):
            uniform = caption.vision(weights, source)
        self.assertTrue(np.isfinite(uniform).all())
        np.testing.assert_array_equal(uniform, np.broadcast_to(uniform[0], uniform.shape))

    def test_decode_preserves_rotary_offsets_cache_and_residuals(self):
        root = "model.text_model."
        rng = np.random.default_rng(17)
        weights = {root + "norm.weight": np.array([.8, 1.1, 1.2, 1.3, 1.4, .75])}
        for i in range(30):
            key = root + f"layers.{i}."
            for norm in ("input_layernorm", "post_attention_layernorm"):
                weights[key + norm + ".weight"] = rng.uniform(.7, 1.3, size=6)
            for label, shape in (
                ("self_attn.q_proj", (192, 6)), ("self_attn.k_proj", (64, 6)), ("self_attn.v_proj", (64, 6)),
                ("self_attn.o_proj", (6, 192)), ("mlp.gate_proj", (7, 6)), ("mlp.up_proj", (7, 6)),
                ("mlp.down_proj", (6, 7)),
            ):
                weights[key + label + ".weight"] = rng.uniform(-.17, .17, size=shape)
        weights["lm_head.weight"] = rng.uniform(-.3, .3, size=(5, 6))
        prefill = np.array([[.2, .4, 1, 2, -1, .7], [1.3, -.1, -.8, .4, 1.2, 3.]])
        token = np.array([[.6, -.9, 1.1, .2, .3, -1.4]])
        cache = {}
        self.assertEqual(caption.next_token(weights, prefill, 5, cache), 3)
        self.assertEqual(caption.next_token(weights, token, 7, cache), 3)
        self.assertEqual(set(cache), set(range(30)))
        self.assertEqual(cache[29][0].shape, (1, 3, 64))
        np.testing.assert_allclose(cache[29][0][0, :, 0], CACHE_POINTS, atol=1e-7)
        np.testing.assert_allclose(token[0], DECODE_POINTS, atol=1e-7)

    def test_load_encodes_prompt_stops_at_eos_and_advances_offsets(self):
        class FixtureTokenizer:
            def encode(self, text, *, add_special_tokens):
                self_test.assertFalse(add_special_tokens)
                prompts.append(text)
                return types.SimpleNamespace(ids=[0, 1] if len(prompts) == 1 else [2])

            def decode(self, tokens):
                return " " + ",".join(map(str, tokens)) + " "

        self_test = self
        prompts, offsets = [], []
        tokenizer = types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_file=lambda _: FixtureTokenizer()))
        embed = np.arange(20, dtype=float).reshape(5, 4)
        image = Image.new("RGB", (2, 2))

        def decode(weights, x, offset, cache):
            if not offsets:
                np.testing.assert_array_equal(x, np.vstack((embed[:2], [[.5] * 4], embed[2])))
            else:
                np.testing.assert_array_equal(x, embed[[3]])
            offsets.append(offset)
            return 3 if len(offsets) == 1 else 4

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "generation_config.json").write_text('{"eos_token_id": 4}')
            with (
                patch.dict(sys.modules, {"tokenizers": tokenizer}),
                patch.object(caption, "weights", return_value={"model.text_model.embed_tokens.weight": embed}) as load,
                patch.object(caption, "vision", return_value=np.full((1, 4), .5)),
                patch.object(caption, "next_token", side_effect=decode),
            ):
                self.assertEqual(caption.load(root, "Describe this.", 3)(image), "3")
            load.assert_called_once_with(root / "model.safetensors")
        self.assertEqual(offsets, [0, 4])
        self.assertEqual(prompts, ["<|im_start|>User:<fake_token_around_image><global-img>",
                                  "<fake_token_around_image>Describe this.<end_of_utterance>\nAssistant:"])


class CaptionWordsTests(unittest.TestCase):
    def test_the_stock_opening_goes_and_the_rest_stays(self):
        from capabilities.loraprep import run
        self.assertEqual(run.plain("In this image we can see a drawing of a house."), "A drawing of a house.")
        self.assertEqual(run.plain("The picture shows two cats.\n"), "Two cats.")
        self.assertEqual(run.plain(" A red boat in this image."), "A red boat in this image.")
        self.assertEqual(run.plain("In this image we can see ."), "In this image we can see .")

    def test_left_out_duplicates_and_model_captions_are_said(self):
        from capabilities.loraprep import run
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "rights.json").write_text(json.dumps([{"index": 0}, {"index": 3, "duplicate_of": 0}]))
            said = run.warnings({}, Path(folder))
            self.assertIn("3 (like 0)", said[0])
            self.assertIn("captions", said[1])
            self.assertEqual(len(run.warnings({"captions": ["a", "b"]}, Path(folder))), 1)
