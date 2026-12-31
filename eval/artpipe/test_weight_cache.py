"""Stand-ins for sequential weight reads and cache/pressure decisions."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from concurrent.futures import ThreadPoolExecutor
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import weight_cache


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux residency")
class WeightCacheTests(unittest.TestCase):
    def setUp(self):
        # The lock on a drive holds for the whole computer. Under a name of their own the tests neither wait for a
        # real job that reads a model nor hold one up.
        real = weight_cache.drive_identity
        self.enterContext(mock.patch.object(weight_cache, "drive_identity", lambda *drive: f"{real(*drive)}-test-{os.getpid()}"))

    def test_only_reads_cold_shards_of_the_selected_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors.index.json").write_text(
                '{"weight_map":{"x":"a.safetensors","y":"b.safetensors","z":"a.safetensors"}}')
            for name in ("a", "b", "unused"):
                (root / (name + ".safetensors")).write_bytes(b"weights")
            with (mock.patch.object(weight_cache, "_physical_ram_mib", return_value=8192),
                  mock.patch.object(weight_cache, "uncached_bytes", side_effect=[0, 7, 7]) as resident,
                  mock.patch.object(weight_cache, "BLOCK_BYTES", 4)):
                self.assertEqual(weight_cache.warm((root,)), 7)
                self.assertEqual([Path(call.args[0].name).name for call in resident.call_args_list],
                                 ["a.safetensors", "b.safetensors", "b.safetensors"])

    def test_pressure_keeps_the_safety_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            path.write_bytes(b"weights")
            with (mock.patch.object(weight_cache, "_physical_ram_mib", side_effect=[8192, 4096]),
                  mock.patch.object(weight_cache, "uncached_bytes", return_value=7)):
                self.assertEqual(weight_cache.warm((path,)), 0)

    def test_explicit_checkpoints_are_read_once_in_caller_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            encoder = root / "z-encoder.gguf"
            decoder = root / "a-decoder.pth"
            for path in (encoder, decoder):
                path.write_bytes(b"weights")
            with (mock.patch.object(weight_cache, "_physical_ram_mib", return_value=8192),
                  mock.patch.object(weight_cache, "uncached_bytes", return_value=7) as resident):
                self.assertEqual(weight_cache.warm((encoder, decoder, encoder)), 14)
            self.assertEqual([Path(call.args[0].name) for call in resident.call_args_list],
                             [encoder, encoder, decoder, decoder])

    def test_cached_weights_do_not_wait_for_the_drive_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            path.write_bytes(b"checkpoint")
            with (mock.patch.object(weight_cache, "available_mib", return_value=4096),
                  mock.patch.object(weight_cache, "uncached_bytes", return_value=0),
                  mock.patch.object(weight_cache, "drive_reader") as reader):
                self.assertEqual(weight_cache.warm((path,)), 0)
            reader.assert_not_called()

    def test_cross_project_reader_waits_for_the_same_drive(self):
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor() as workers:
            root = Path(directory)
            paths = [root / f"project-{index}/model.safetensors" for index in range(2)]
            for path in paths:
                path.parent.mkdir()
                path.write_bytes(b"weights")
            waiting = Event()

            def second_reader():
                with paths[1].open("rb") as model, weight_cache.drive_reader(model) as acquired:
                    return acquired

            with (paths[0].open("rb") as model, weight_cache.drive_reader(model),
                  mock.patch.object(weight_cache, "available_mib", side_effect=lambda: waiting.set() or 1024)):
                result = workers.submit(second_reader)
                self.assertTrue(waiting.wait(2))
                self.assertFalse(result.done())
            self.assertTrue(result.result(timeout=2))

    def test_pressure_interrupts_a_large_read_between_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            path.write_bytes(b"checkpoint")
            with (mock.patch.object(weight_cache, "available_mib", side_effect=[4096, 4096, 0]),
                  mock.patch.object(weight_cache, "uncached_bytes", return_value=10),
                  mock.patch.object(weight_cache, "BLOCK_BYTES", 4),
                  mock.patch.object(weight_cache, "PRESSURE_CHECK_BYTES", 4)):
                self.assertEqual(weight_cache.warm((path,)), 4)

    def test_partial_residency_reads_only_missing_stretches_and_merges_small_gaps(self):
        import mmap
        import os

        mib = weight_cache.MIB
        size = 16 * mib
        page = mmap.PAGESIZE
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.safetensors"
            with path.open("wb") as fh:
                fh.write(b"\x5a" * size)
                fh.flush()
                os.fsync(fh.fileno())
            with path.open("rb", buffering=0) as fh:
                os.posix_fadvise(fh.fileno(), 2 * mib, 2 * mib, os.POSIX_FADV_DONTNEED)
                os.posix_fadvise(fh.fileno(), 4 * mib + 512 * 1024, mib, os.POSIX_FADV_DONTNEED)
                os.posix_fadvise(fh.fileno(), 12 * mib, 2 * mib, os.POSIX_FADV_DONTNEED)
                real_missing = weight_cache.uncached_bytes(fh, size)
            if real_missing > 0:
                with path.open("rb", buffering=0) as fh:
                    runs = weight_cache.uncached_runs(fh, size)
                self.assertEqual(runs, [(2 * mib, 5 * mib + 512 * 1024), (12 * mib, 14 * mib)])
                expected_read = sum(e - s for s, e in runs)
                with mock.patch.object(weight_cache, "available_mib", return_value=4096):
                    got = weight_cache.warm((path,))
                self.assertEqual(got, expected_read)
                with path.open("rb", buffering=0) as fh:
                    self.assertEqual(weight_cache.uncached_bytes(fh, size), 0)
            else:
                # tmpfs ignores POSIX_FADV_DONTNEED; test run merging and seeked reads deterministically
                flags = bytearray(b"\x01" * (size // page))
                flags[(2 * mib) // page:(4 * mib) // page] = b"\x00" * ((2 * mib) // page)
                flags[(4 * mib + 512 * 1024) // page:(5 * mib + 512 * 1024) // page] = b"\x00" * (mib // page)
                flags[(12 * mib) // page:(14 * mib) // page] = b"\x00" * ((2 * mib) // page)
                with (mock.patch.object(weight_cache, "_mincore_flags", return_value=bytes(flags)),
                      mock.patch.object(weight_cache, "available_mib", return_value=4096)):
                    with path.open("rb", buffering=0) as fh:
                        runs = weight_cache.uncached_runs(fh, size)
                    self.assertEqual(runs, [(2 * mib, 5 * mib + 512 * 1024), (12 * mib, 14 * mib)])
                    self.assertEqual(weight_cache.warm((path,)), 5 * mib + 512 * 1024)

    def test_pressure_stops_across_partial_stretches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "part.safetensors"
            path.write_bytes(b"0123456789abcdef")
            with (mock.patch.object(weight_cache, "available_mib", side_effect=[4096, 4096, 0]),
                  mock.patch.object(weight_cache, "uncached_bytes", return_value=8),
                  mock.patch.object(weight_cache, "uncached_runs", return_value=[(2, 6), (10, 14)]),
                  mock.patch.object(weight_cache, "BLOCK_BYTES", 4),
                  mock.patch.object(weight_cache, "PRESSURE_CHECK_BYTES", 4)):
                self.assertEqual(weight_cache.warm((path,)), 4)
