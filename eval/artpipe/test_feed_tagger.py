"""CPU-only contracts for image preprocessing and the gallery tagger worker."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
import feed_tagger as tagger


class OutOfMemoryError(RuntimeError):
    pass


class FeedTaggerTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / "feed.sqlite"
        with sqlite3.connect(self.db) as database:
            database.execute("CREATE TABLE tags(sha TEXT)")
        self.model = mock.Mock()
        self.processor = mock.Mock()
        self.cuda = mock.Mock(OutOfMemoryError=OutOfMemoryError)
        self.cuda.is_available.return_value = True
        self.torch = types.SimpleNamespace(cuda=self.cuda, float16=object())
        self.lease = mock.Mock(return_value=contextmanager(lambda: (yield))())
        self.enterContext(mock.patch.dict(sys.modules, {
            "torch": self.torch,
            "broker_runner": types.SimpleNamespace(gpu=self.lease),
        }))

    def image(self, name, rgba=(10, 20, 30, 255), size=(3, 5)):
        path = self.root / name
        Image.new("RGBA", size, rgba).save(path)
        return path

    def job(self, name, color=(10, 20, 30, 255), **values):
        return dict(path=str(self.image(name, color)), mtime=12.5, **values)

    def main(self, jobs):
        output = io.StringIO()
        connect = sqlite3.connect
        with (
            mock.patch.object(tagger, "limit_cpus") as limits,
            mock.patch.object(sys, "argv", ["feed_tagger.py", "--home", str(self.root), "--db", str(self.db)]),
            mock.patch.object(sys, "stdin", io.StringIO(json.dumps(jobs))),
            mock.patch.object(sys, "path", sys.path.copy()),
            mock.patch.object(tagger.sqlite3, "connect", wraps=connect) as sql,
            redirect_stdout(output),
        ):
            tagger.main()
            limits.assert_called_once_with()
        sql.assert_called_once_with(f"file:{self.db}?mode=ro", uri=True, timeout=30)
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_import_defaults_keep_explicit_thread_counts(self):
        env = dict(os.environ)
        for key in ["MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TOKENIZERS_PARALLELISM"]:
            env.pop(key, None)
        env["OMP_NUM_THREADS"] = "5"
        code = """
import json, os, sys
sys.path.insert(0, 'tools/dev')
import feed_tagger
print(json.dumps({k:os.environ.get(k) for k in (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'TOKENIZERS_PARALLELISM')}))
"""
        result = subprocess.run([sys.executable, "-I", "-c", code], env=env, cwd=ROOT,
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), {
            "OMP_NUM_THREADS": "5", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
        })

    def test_json_emission_flushes_and_cpu_affinity_is_bounded(self):
        out = mock.Mock(spec=io.StringIO())
        with mock.patch.object(sys, "stdout", out):
            tagger.emit({"path": "synthetic.png", "mtime": 1.5})
        self.assertEqual("".join(call.args[0] for call in out.write.call_args_list),
                         '{"path": "synthetic.png", "mtime": 1.5}\n')
        out.flush.assert_called_once_with()
        with (
            mock.patch.object(tagger.os, "sched_getaffinity", return_value={11, 1, 3, 4, 7, 9, 2, 6}) as available,
            mock.patch.object(tagger.os, "sched_setaffinity") as set_cpus,
            mock.patch.object(tagger.os, "nice") as nice,
        ):
            tagger.limit_cpus()
        available.assert_called_once_with(0)
        set_cpus.assert_called_once_with(0, {3, 4, 6, 7, 9, 11})
        nice.assert_called_once_with(10)
        with mock.patch.object(tagger.os, "sched_getaffinity", side_effect=OSError):
            tagger.limit_cpus()

    def test_image_digest_and_rgb_flatten_before_bounded_resize(self):
        rgba = (16, 96, 192, 128)
        path = self.image("wide.png", rgba, (1040, 1))
        digest, thumb = tagger.load_image(path)
        expected = hashlib.sha256(b"1040x1:" + bytes(rgba) * 1040).hexdigest()
        self.assertEqual(digest, expected)
        self.assertEqual((thumb.mode, thumb.size), ("RGB", (1024, 1)))
        self.assertEqual(thumb.getpixel((1023, 0)), (135, 175, 223))
        tall = self.image("tall.png", rgba, (1, 1105))
        self.assertEqual(tagger.load_image(tall)[1].size, (1, 1024))
        exact = self.image("exact.png", rgba, (1024, 1))
        with mock.patch.object(Image.Image, "resize", wraps=Image.Image.resize) as resize:
            self.assertEqual(tagger.load_image(exact)[1].size, (1024, 1))
        resize.assert_not_called()

    def test_image_loader_converts_rgb_to_opaque_rgba_before_hashing(self):
        path = self.root / "rgb.png"
        Image.new("RGB", (2, 2), (21, 67, 88)).save(path)
        digest, flat = tagger.load_image(path)
        self.assertEqual(digest, hashlib.sha256(b"2x2:" + bytes([21, 67, 88, 255]) * 4).hexdigest())
        self.assertEqual((flat.mode, flat.size, flat.getpixel((0, 0))), ("RGB", (2, 2), (21, 67, 88)))

    def test_file_digest_covers_multiple_chunks(self):
        body = b"x" * (1 << 20) + b"tail"
        path = self.root / "payload"
        path.write_bytes(body)
        self.assertEqual(tagger.file_sha(path), hashlib.sha256(body).hexdigest())
        stream = mock.Mock(wraps=io.BytesIO(body))
        opened = mock.MagicMock()
        opened.__enter__.return_value = stream
        with mock.patch("builtins.open", return_value=opened) as open_file:
            self.assertEqual(tagger.file_sha(path), hashlib.sha256(body).hexdigest())
        open_file.assert_called_once_with(path, "rb")
        self.assertEqual(stream.read.call_args_list, [mock.call(1 << 20)] * 3)

    def test_wd_opens_pinned_cpu_session_and_reads_csv_categories(self):
        base = self.root / "models" / "wd-swinv2-tagger-v3-r8"
        base.mkdir(parents=True)
        (base / "selected_tags.csv").write_text("name,category\nblue_umbrellas,0\nfigure_one,4\n")
        library = types.SimpleNamespace(SessionOptions=types.SimpleNamespace, InferenceSession=mock.Mock())
        with mock.patch.dict(sys.modules, {"onnxruntime": library}):
            session, names, categories = tagger.wd_session(self.root)
        self.assertIs(session, library.InferenceSession.return_value)
        self.assertEqual(names, ["blue umbrellas", "figure one"])
        np.testing.assert_array_equal(categories, [0, 4])
        self.assertEqual(library.InferenceSession.call_args.args[0], str(base / "model.onnx"))
        options = library.InferenceSession.call_args.args[1]
        self.assertEqual(vars(options), {"intra_op_num_threads": 3, "inter_op_num_threads": 1})
        self.assertEqual(library.InferenceSession.call_args.kwargs, {"providers": ["CPUExecutionProvider"]})

    def test_wd_preprocess_centers_bgr_and_sorts_filters_caps_labels(self):
        image = Image.new("RGB", (4, 12), (20, 70, 130))
        ignore = sorted(tagger.VOCAB["ignore_tags"])[0]
        names = [f"tag {i}" for i in range(39)] + ["edge", "extra", "weak", ignore, "rating",
                                               "first", "third", "second", "fourth", "fifth"]
        cats = np.array([0] * 43 + [9] + [4] * 5)
        scores = np.array([.9 - i * .01 for i in range(39)] + [.35, .35, .349, .99, 1.,
                                                             .98, .85, .86, .85, .849])
        session = mock.Mock()
        session.get_inputs.return_value = [types.SimpleNamespace(name="pixels")]
        session.run.return_value = [scores[None, :]]
        general, chars = tagger.wd_tags(session, names, cats, image)
        self.assertEqual(general, names[:40])
        self.assertEqual(chars, ["first", "second", "third"])
        args = session.run.call_args.args
        self.assertIsNone(args[0])
        self.assertEqual(set(args[1]), {"pixels"})
        array = args[1]["pixels"]
        self.assertEqual((array.shape, array.dtype, array.flags.c_contiguous), ((1, 448, 448, 3), np.float32, True))
        np.testing.assert_array_equal(array[0, 224, 224], [130, 70, 20])
        np.testing.assert_array_equal(array[0, 224, 125], [255, 255, 255])
        np.testing.assert_array_equal(array[0, 224, 350], [255, 255, 255])

    def test_wd_thresholds_and_sort_use_the_same_row_score(self):
        image = Image.new("RGB", (3, 3), (20, 70, 130))
        session = mock.Mock()
        session.get_inputs.return_value = [types.SimpleNamespace(name="pixels")]
        session.run.return_value = [np.array([[.4, .3, .8, .37, .7, .2]])]
        names = ["modest", "too low", "strongest", "barely above", "strong", "under"]
        self.assertEqual(tagger.wd_tags(session, names, np.zeros(6), image),
                         (["strongest", "strong", "modest", "barely above"], []))

    def test_florence_loads_cpu_weights_and_uses_fixed_generation_parameters(self):
        pretrain = mock.Mock()
        auto = mock.Mock()
        pretrain.from_pretrained.return_value.eval.return_value = self.model
        auto.from_pretrained.return_value = self.processor
        self.torch.no_grad = mock.Mock(return_value=contextmanager(lambda: (yield))())
        with mock.patch.dict(sys.modules, {"transformers": types.SimpleNamespace(
            Florence2ForConditionalGeneration=pretrain, AutoProcessor=auto,
        )}):
            model, processor = tagger.florence_cpu(self.root)
        folder = str(self.root / "models/florence-2-large-r8")
        self.assertIs(model, self.model)
        self.assertIs(processor, self.processor)
        pretrain.from_pretrained.assert_called_once_with(folder, dtype=self.torch.float16)
        pretrain.from_pretrained.return_value.eval.assert_called_once_with()
        auto.from_pretrained.assert_called_once_with(folder)

        inputs = mock.Mock()
        inputs.to.return_value = {"pixels": "tensor", "ids": "token ids"}
        processor.return_value = inputs
        model.generate.return_value = [[1, 3]]
        processor.batch_decode.return_value = ["synthetic response", "distractor"]
        processor.post_process_generation.return_value = {"<CAPTION>": "one cap", "<OD>": "other"}
        run, gpu_model = tagger.florence(model, processor)
        image = Image.new("RGB", (3, 5))
        self.assertEqual(run("<CAPTION>", image), "one cap")
        self.assertIs(gpu_model, model)
        model.to.assert_called_once_with("cuda")
        processor.assert_called_once_with(text="<CAPTION>", images=image, return_tensors="pt")
        inputs.to.assert_called_once_with("cuda", self.torch.float16)
        model.generate.assert_called_once_with(pixels="tensor", ids="token ids", max_new_tokens=64, num_beams=2, do_sample=False)
        processor.batch_decode.assert_called_once_with([[1, 3]], skip_special_tokens=False)
        processor.post_process_generation.assert_called_once_with("synthetic response", task="<CAPTION>", image_size=(3, 5))
        self.torch.no_grad.assert_called_once_with()

    def test_main_reports_database_hit_failed_image_and_no_gpu_in_source_order(self):
        old = self.job("old.png")
        checksum = tagger.file_sha(old["path"])
        with sqlite3.connect(self.db) as db:
            db.execute("INSERT INTO tags VALUES (?)", (checksum,))
        bad = dict(path=str(self.root / "bad.png"), mtime=3.)
        current = self.job("new.png", (11, 20, 30, 255))
        self.cuda.is_available.return_value = False
        with mock.patch.object(tagger, "florence_cpu") as loader:
            rows = self.main([old, bad, current])
        self.assertEqual(rows[0], {**old, "sha": checksum, "pixel": tagger.load_image(old["path"])[0]})
        self.assertEqual({k: rows[1][k] for k in bad}, bad)
        self.assertTrue(rows[1]["error"].startswith("FileNotFoundError:"))
        self.assertEqual(rows[2:], [{**current, "error": "no GPU", "retry": True}])
        loader.assert_not_called()

    def test_main_yields_exact_photo_illustration_oom_and_task_error_rows(self):
        jobs = [self.job(f"img-{i}.png", (i, 40, 70, 255), **({"illustration": True} if i == 1 else {}))
                for i in range(6)]
        commands = []
        def infer(task, image):
            i = image.getpixel((0, 0))[0]
            commands.append((i, task))
            if task == "<OD>" and i == 0:
                return {"labels": [" Cat ", "cat", "", *[f"Label {idx}" for idx in range(24)]]}
            if task == "<OD>" and i == 5:
                return {}
            if task != "<CAPTION>":
                raise AssertionError(task)
            return [" a cottage ", " a photograph ", " An illustration of a castle ",
                    OutOfMemoryError(), ValueError("decode failed"), " one person "][i]
        def run(task, image):
            value = infer(task, image)
            if isinstance(value, Exception):
                raise value
            return value
        wd_bundle = (object(), ["general"], np.array([0]))
        gpu_active = False

        @contextmanager
        def lease():
            nonlocal gpu_active
            gpu_active = True
            try:
                yield
            finally:
                gpu_active = False

        def cpu_tags(*args):
            self.assertFalse(gpu_active)
            return ["tree"], ["named person"]

        self.lease.return_value = lease()
        with (
            mock.patch.object(tagger, "florence_cpu", return_value=(self.model, self.processor)) as load,
            mock.patch.object(tagger, "florence", return_value=(run, self.model)) as move,
            mock.patch.object(tagger, "wd_session", return_value=wd_bundle) as wd,
            mock.patch.object(tagger, "wd_tags", side_effect=cpu_tags) as tags,
            mock.patch.object(tagger, "make_room") as room,
        ):
            rows = self.main(jobs)
        load.assert_called_once_with(str(self.root))
        move.assert_called_once_with(self.model, self.processor)
        wd.assert_called_once_with(str(self.root))
        self.assertEqual(tags.call_count, 2)
        for call in tags.call_args_list:
            self.assertEqual(call.args[:3], wd_bundle)
        room.assert_called_once_with(3000)
        self.lease.assert_called_once_with(
            {"model": "feed-tagger", "transient": True, "task": "gallery:feed-tagger", "resources": {"vram_mib": 3000, "estimated": True}},
            -2, None,
        )
        self.assertEqual(commands, [(0, "<CAPTION>"), (0, "<OD>"), (1, "<CAPTION>"), (2, "<CAPTION>"),
                                    (3, "<CAPTION>"), (4, "<CAPTION>"), (5, "<CAPTION>"), (5, "<OD>")])
        self.assertEqual(len(rows), 6)
        for i in (0, 1, 2, 5):
            job = jobs[i]
            self.assertEqual((rows[i]["path"], rows[i]["mtime"]), (job["path"], 12.5))
            self.assertEqual(rows[i]["sha"], tagger.file_sha(job["path"]))
            self.assertEqual(rows[i]["pixel"], tagger.load_image(job["path"])[0])
        self.assertEqual(rows[0]["data"], dict(tags=[], chars=[], caption="a cottage",
                                              objects=["cat", *[f"label {i}" for i in range(19)]], model="florence"))
        for i, caption in ((1, "a photograph"), (2, "An illustration of a castle")):
            self.assertEqual(rows[i]["data"], dict(tags=["tree"], chars=["named person"], caption=caption,
                                                  objects=[], model="wd+florence"))
        self.assertEqual(rows[3], {**jobs[3], "error": "GPU out of memory", "retry": True})
        self.assertEqual(rows[4], {**jobs[4], "error": "ValueError: decode failed"})
        self.assertEqual(rows[5]["data"], dict(tags=[], chars=[], caption="one person", objects=[], model="florence"))
        self.assertEqual(self.cuda.empty_cache.call_count, 2)
        self.model.to.assert_called_once_with("cpu")

    def test_main_reports_model_load_and_lease_errors_at_two_hundred_characters(self):
        job = self.job("bad-model.png", illustration=True)
        with (
            mock.patch.object(tagger, "florence_cpu", return_value=(self.model, self.processor)),
            mock.patch.object(tagger, "wd_session", side_effect=OSError("w" * 300)),
        ):
            row, = self.main([job])
        self.assertEqual(row, {"path": job["path"], "mtime": 12.5, "retry": True,
                               "error": "models: OSError: " + "w" * 183})
        self.lease.assert_not_called()
        self.lease.side_effect = TimeoutError("x" * 300)
        with (
            mock.patch.object(tagger, "florence_cpu", return_value=(self.model, self.processor)),
            mock.patch.object(tagger, "wd_session", return_value=object()),
        ):
            row, = self.main([job])
        self.assertEqual(row, {"path": job["path"], "mtime": 12.5, "retry": True,
                               "error": "lease: TimeoutError: " + "x" * 179})

    def test_main_requires_home_option_even_for_an_empty_database(self):
        stderr = io.StringIO()
        with (
            mock.patch.object(tagger, "limit_cpus") as limits,
            mock.patch.object(sys, "stdin", io.StringIO("[]")),
            mock.patch.object(sys, "argv", ["feed_tagger.py", "--db", str(self.db)]),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as failure,
        ):
            tagger.main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("--home", stderr.getvalue())
        limits.assert_not_called()

    def test_lease_cleanup_error_does_not_duplicate_completed_rows(self):
        job = self.job("finished.png")
        def load(_home):
            self.assertEqual(sys.path[0], str(ROOT / "tools/artpipe"))
            return self.model, self.processor

        @contextmanager
        def cleanup_fails():
            yield
            raise RuntimeError("cleanup failed")

        self.lease.return_value = cleanup_fails()
        with (
            mock.patch.object(tagger, "florence_cpu", side_effect=load),
            mock.patch.object(tagger, "florence", return_value=(lambda task, _image: "ok" if task == "<CAPTION>" else {},
                                                               self.model)),
            mock.patch.object(tagger, "make_room"),
        ):
            row, = self.main([job])
        self.assertEqual(row["data"], dict(tags=[], chars=[], caption="ok", objects=[], model="florence"))

    def test_make_room_requests_free_only_once_on_idle_local_and_waits(self):
        import gc
        import time
        import urllib.request

        config = types.SimpleNamespace(comfy=mock.Mock(return_value={"local": True, "url": "http://fixture"}),
                                       free_local_comfy=mock.Mock())
        reply = mock.Mock()
        reply.read.return_value = b'{"queue_running": [], "queue_pending": []}'
        self.cuda.mem_get_info.side_effect = [(999 << 20, 0), (1000 << 20, 0), (3000 << 20, 0)]
        with (
            mock.patch.dict(sys.modules, {"art_config": config}),
            mock.patch.object(urllib.request, "urlopen", return_value=reply) as open_url,
            mock.patch.object(time, "monotonic", side_effect=[0., 3., 5.]),
            mock.patch.object(time, "sleep") as sleep,
            mock.patch.object(gc, "collect") as collect,
            mock.patch.object(sys, "path", sys.path.copy()),
        ):
            tagger.make_room(3000)
            self.assertEqual(sys.path[0], str(ROOT / "tools/artpipe"))
        config.comfy.assert_called_once_with()
        open_url.assert_called_once_with("http://fixture/queue", timeout=5)
        config.free_local_comfy.assert_called_once_with(timeout=15)
        self.assertEqual(collect.call_count, 3)
        self.assertEqual(self.cuda.empty_cache.call_count, 3)
        self.assertEqual(sleep.call_args_list, [mock.call(2), mock.call(2)])

    def test_make_room_times_out_when_comfy_is_busy_or_remote(self):
        import time
        import urllib.request

        for local in (True, False):
            config = types.SimpleNamespace(comfy=mock.Mock(return_value={"local": local, "url": "http://fixture"}),
                                           free_local_comfy=mock.Mock())
            reply = mock.Mock()
            reply.read.return_value = b'{"queue_running": [1], "queue_pending": []}'
            self.cuda.mem_get_info.side_effect = [(400 << 20, 0), (400 << 20, 0), (400 << 20, 0)]
            with (
                self.subTest(local=local),
                mock.patch.dict(sys.modules, {"art_config": config}),
                mock.patch.object(urllib.request, "urlopen", return_value=reply) as open_url,
                mock.patch.object(time, "monotonic", side_effect=[5., 125., 126.]),
                mock.patch.object(time, "sleep") as sleep,
                mock.patch.object(sys, "path", sys.path.copy()),
                self.assertRaisesRegex(TimeoutError, "^only 400 MiB of GPU memory free, need 3000$"),
            ):
                tagger.make_room(3000)
            sleep.assert_called_once_with(2)
            config.free_local_comfy.assert_not_called()
            self.assertEqual(open_url.call_count, int(local))


if __name__ == "__main__":
    unittest.main()
