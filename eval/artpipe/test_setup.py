"""Offline fixtures for setup. Never run an external installer or contact a server."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import setup_runtime as setup
import setup_tools as tools


def response(data, start=None):
    stream = io.BytesIO(data)
    stream.status = 200 if start is None else 206
    stream.headers = {"Content-Range": f"bytes {start}-{len(data) + (start or 0) - 1}/*"}
    return stream


def pin(data, **options):
    return {"url": "https://example.invalid/fixture", "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), **options}


def bundle(folder, files):
    """Pack a tarball whose members sit under one folder, the way the pinned archives do."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as tar:
        for name, body in files.items():
            member = tarfile.TarInfo(f"{folder}/{name}")
            member.size = len(body)
            tar.addfile(member, io.BytesIO(body))
    return data.getvalue()


# Neither the fixture row nor its lock names a platform, so the module default picks this directory.
PYTHON_URL = "https://example.invalid/cpython/3.12.11/cpython-3.12.11.tar.gz"
PYTHON_TARGET = "cpython-3.12.11-linux-x86_64-gnu"


class SetupTests(unittest.TestCase):
    def setUp(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(exist_ok=True, parents=True)
        folder = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dest = self.root / "fixture"
        self.part = self.root / "fixture.part"

    def installed(self, name, executable, version="1.2.3"):
        """Stage a package whose receipt already matches the pin fingerprint."""
        dest = self.root / "packages" / name
        (dest / executable).parent.mkdir(parents=True)
        (dest / executable).write_bytes(b"binary")
        tools.stamp(dest, "pin", [executable])
        return dest

    def python_installer(self):
        row = pin(b"cpython", version="3.12.11", url=PYTHON_URL)
        return tools.Tools(self.root, {"archives": {"python": row}})

    def pinned_directory(self, target=PYTHON_TARGET):
        """Create the root-local directory uv manages, so no download is due."""
        directory = self.root / "data/artpipe/comfy/python" / target
        directory.mkdir(parents=True)
        return directory

    @patch.object(tools, "urlopen")
    def test_partial_resume_and_verified_reuse(self, fetch):
        row = pin(b"abcdef")
        fetch.side_effect = [response(b"ab"), response(b"cdef", 2)]
        with self.assertRaisesRegex(OSError, "resume"):
            tools.download(row, self.dest)
        self.assertEqual(self.part.read_bytes(), b"ab")
        self.assertEqual(tools.download(row, self.dest), 4)
        self.assertEqual(fetch.call_args.args[0].get_header("Range"), "bytes=2-")
        self.assertEqual(tools.download(row, self.dest), 0)
        self.assertEqual(fetch.call_count, 2)
        self.assertFalse(self.part.exists())

    @patch.object(tools, "urlopen")
    def test_bad_range_ignored_range_and_sha512(self, fetch):
        self.part.write_bytes(b"abc")
        row = pin(b"abcdef")
        row["sha512"] = hashlib.sha512(b"abcdef").hexdigest()
        del row["sha256"]
        fetch.side_effect = [response(b"ef", 4), response(b"abcdef")]
        with self.assertRaisesRegex(ValueError, "range"):
            tools.download(row, self.dest)
        self.assertEqual(self.part.read_bytes(), b"abc")
        self.assertEqual(tools.download(row, self.dest), 6)
        self.assertEqual(self.dest.read_bytes(), b"abcdef")

    @patch.object(tools, "urlopen")
    def test_corruption_is_not_published_and_existing_file_is_preserved(self, fetch):
        row = pin(b"abc")
        fetch.return_value = response(b"bad")
        with self.assertRaisesRegex(ValueError, "sha256"):
            tools.download(row, self.dest)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.part.exists())
        self.dest.write_bytes(b"old")
        with self.assertRaisesRegex(ValueError, "preserved"):
            tools.download(row, self.dest)
        self.assertEqual(self.dest.read_bytes(), b"old")
        fetch.assert_called_once()

    @patch.object(tools, "urlopen")
    def test_insufficient_space_stops_before_network(self, fetch):
        with patch.object(tools.shutil, "disk_usage", return_value=Mock(free=1)):
            with self.assertRaisesRegex(OSError, "disk"):
                tools.download(pin(b"ab"), self.dest)
        fetch.assert_not_called()

    @patch.object(tools, "urlopen")
    def test_a_disk_holding_exactly_the_remainder_is_enough(self, fetch):
        fetch.return_value = response(b"abcdef")
        with patch.object(tools.shutil, "disk_usage", return_value=Mock(free=6)):
            self.assertEqual(tools.download(pin(b"abcdef"), self.dest), 6)
        self.assertEqual(self.dest.read_bytes(), b"abcdef")

    @patch.object(tools, "urlopen")
    def test_a_declared_mirror_covers_a_failed_primary_url(self, fetch):
        row = pin(b"abcdef")
        row["mirror"] = "https://mirror.example.invalid/fixture"
        fetch.side_effect = [OSError("offline"), response(b"abcdef")]
        self.assertEqual(tools.download(row, self.dest), 6)
        self.assertEqual(self.dest.read_bytes(), b"abcdef")
        self.assertEqual([call.args[0].full_url for call in fetch.call_args_list],
                         [row["url"], row["mirror"]])

    @patch.object(tools, "urlopen")
    def test_a_failure_without_a_mirror_is_not_replaced(self, fetch):
        fetch.side_effect = OSError("offline")
        with self.assertRaisesRegex(OSError, "offline"):
            tools.download(pin(b"abcdef"), self.dest)
        self.assertEqual(fetch.call_count, 1)

    @patch.object(tools, "urlopen")
    def test_more_bytes_than_pinned_are_discarded(self, fetch):
        fetch.return_value = response(b"abcdef")
        unlink = Path.unlink
        with self.part.open("xb") as partial:
            def unlink_closed(path):
                self.assertTrue(partial.closed, "Close the partial before deleting it on Windows")
                unlink(path)

            with (patch.object(Path, "open", return_value=partial),
                  patch.object(Path, "unlink", autospec=True, side_effect=unlink_closed),
                  self.assertRaisesRegex(ValueError, "Unexpected download size")):
                tools.download(pin(b"abcd"), self.dest)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.part.exists())

    @patch.object(tools, "urlopen")
    def test_restart_preserves_a_partial_with_another_name(self, fetch):
        saved = self.root / "saved-partial"
        saved.write_bytes(b"abc")
        try:
            os.link(saved, self.part)
        except OSError as exc:
            self.skipTest(f"Hard links unavailable: {exc}")
        fetch.return_value = response(b"abcdef")
        with self.assertRaisesRegex(ValueError, "partial.*preserved"):
            tools.download(pin(b"abcdef"), self.dest)
        self.assertEqual(saved.read_bytes(), b"abc")
        self.assertTrue(self.part.samefile(saved))
        self.assertFalse(self.dest.exists())
        fetch.assert_not_called()

    def test_run_returns_the_stripped_stdout_of_the_command(self):
        self.assertEqual(tools.run(sys.executable, "-c", "print('pinned')"), "pinned")

    def test_a_failed_command_reports_a_bounded_tail(self):
        noise = "E" * 4000
        with self.assertRaises(RuntimeError) as caught:
            tools.run(sys.executable, "-c", "import sys; sys.stderr.write('E' * 4000); sys.exit(7)")
        self.assertEqual(str(caught.exception).split("failed: ", 1)[1], noise[-1200:])

    def test_ready_reports_a_path_that_was_never_installed_as_false(self):
        self.assertIs(tools.ready(self.root / "never-installed", "pin"), False)

    @patch.object(tools, "run", return_value="uv 1.2.3")
    @patch.object(tools, "urlopen")
    def test_install_binary_once_and_detect_mutation(self, fetch, run):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("scripts/uv", b"binary")
        fetch.return_value = response(data.getvalue())
        row = pin(data.getvalue(), member="scripts/uv", version="1.2.3", executable="uv")
        installer = tools.Tools(self.root, {"archives": {"uv": row}})
        exe = installer.binary("uv")
        self.assertEqual(exe, self.root / "packages/uv/uv")
        self.assertEqual(installer.binary("uv"), exe)
        exe.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "preserved"):
            installer.binary("uv")
        fetch.assert_called_once()
        self.assertEqual(run.call_count, 2)

    @patch.object(tools, "run", return_value="ffmpeg version n8.1.3")
    @patch.object(tools, "urlopen")
    def test_the_ffmpeg_receipt_also_covers_the_companion_probe(self, fetch, run):
        folder = "ffmpeg-fixture"
        data = bundle(folder, {"bin/ffmpeg": b"one", "bin/ffprobe": b"two"})
        fetch.return_value = response(data)
        row = pin(data, version="n8.1.3", folder=folder, executable="bin/ffmpeg")
        installer = tools.Tools(self.root, {"archives": {"ffmpeg": row}})
        self.assertEqual(installer.binary("ffmpeg"), self.root / "packages/ffmpeg/bin/ffmpeg")
        (self.root / "packages/ffmpeg/bin/ffprobe").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "preserved"):
            installer.binary("ffmpeg")

    @patch.object(tools, "run")
    def test_the_version_probe_asks_each_binary_with_the_flag_it_understands(self, run):
        run.side_effect = ["ffmpeg version n8.1.3", "tool 1.2.3"]
        ffmpeg = self.installed("ffmpeg", "bin/ffmpeg", version="n8.1.3")
        plain = self.installed("tool", "tool")
        lock = {"archives": {"ffmpeg": {"version": "n8.1.3", "executable": "bin/ffmpeg", "sha256": "pin"},
                             "tool": {"version": "1.2.3", "executable": "tool", "sha256": "pin"}}}
        installer = tools.Tools(self.root, lock)
        self.assertEqual(installer.binary("ffmpeg"), ffmpeg / "bin/ffmpeg")
        self.assertEqual(run.call_args.args, (ffmpeg / "bin/ffmpeg", "-version"))
        self.assertEqual(installer.binary("tool"), plain / "tool")
        self.assertEqual(run.call_args.args, (plain / "tool", "--version"))

    @patch.object(tools, "run")
    def test_a_version_mismatch_is_reported_with_a_bounded_head_of_the_output(self, run):
        output = "tool 9.9.9 " + "x" * 400
        run.return_value = output
        self.installed("tool", "tool")
        installer = tools.Tools(self.root,
                                {"archives": {"tool": {"version": "1.2.3", "executable": "tool",
                                                       "sha256": "pin"}}})
        with self.assertRaisesRegex(ValueError, "Unexpected tool version") as caught:
            installer.binary("tool")
        self.assertEqual(str(caught.exception), f"Unexpected tool version: {output[:120]}")

    @patch.object(tools, "urlopen")
    def test_fetch_keeps_each_archive_under_a_versioned_cache_name(self, fetch):
        fetch.return_value = response(b"abcdef")
        installer = tools.Tools(self.root, {"archives": {"fixture": pin(b"abcdef", version="1.2.3")}})
        self.assertEqual(installer.cache, self.root / "data/artpipe/cache/setup")
        self.assertEqual(installer.fetch("fixture"), installer.cache / "fixture-1.2.3")
        self.assertEqual((installer.cache / "fixture-1.2.3").read_bytes(), b"abcdef")

    @patch.object(tools, "urlopen")
    def test_the_transfer_counter_counts_what_this_run_downloads(self, fetch):
        fetch.return_value = response(b"abcdef")
        installer = tools.Tools(self.root, {"archives": {"fixture": pin(b"abcdef", version="1.2.3")}})
        self.assertEqual(installer.transferred, 0)
        installer.fetch("fixture")
        self.assertEqual(installer.transferred, 6)

    def test_archive_cannot_write_outside_stage(self):
        stage = self.root / "stage"
        stage.mkdir()
        with tarfile.open(self.dest, "w") as archive:
            archive.addfile(tarfile.TarInfo("../escape"))
        with self.assertRaises(tarfile.FilterError):
            tools.extract(self.dest, {"folder": "archive"}, stage)
        self.assertFalse((self.root / "escape").exists())

    @patch.object(tools, "urlopen")
    def test_a_placed_archive_lands_whole_with_a_receipt_and_is_reused(self, fetch):
        zipped = io.BytesIO()
        with zipfile.ZipFile(zipped, "w") as archive:
            archive.writestr("tool", b"binary")
            archive.writestr("LICENSE", b"terms")
        tarred = bundle("Tool-1.0", {"bin/tool": b"binary", "LICENSE": b"terms"})
        for name, data, extra in (("flat", zipped.getvalue(), {"executable": "tool"}),
                                  ("nested", tarred, {"executable": "bin/tool", "folder": "Tool-1.0"})):
            with self.subTest(archive=name):
                fetch.reset_mock()
                fetch.return_value = response(data)
                row = pin(data, version="1.0", into=name + "-1.0", **extra)
                installer = tools.Tools(self.root, {"archives": {name: row}})
                exe = installer.place(name)
                self.assertEqual(exe, self.root / f"packages/{name}-1.0" / extra["executable"])
                self.assertEqual(exe.read_bytes(), b"binary")
                self.assertEqual((self.root / f"packages/{name}-1.0/LICENSE").read_bytes(), b"terms")
                installer.place(name)
                fetch.assert_called_once()
                exe.write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "preserved"):
                    installer.place(name)

    def test_the_rife_stage_brings_its_weights(self):
        installer = tools.Tools(self.root, {"archives": {}})
        with patch.object(installer, "worker") as worker, patch("install_rife.weights") as weights:
            installer.rife("python")
        worker.assert_called_once_with("rife", "python")
        weights.assert_called_once_with()

    @patch.object(tools.shutil, "which", return_value=None)
    def test_the_font_atlas_stage_names_the_missing_compiler(self, which):
        installer = tools.Tools(self.root, {"archives": {}})
        with self.assertRaisesRegex(OSError, "cmake, a C\\+\\+ compiler"):
            installer.gapkit("fontatlas")

    def test_reject_install_path_alias(self):
        (self.root / "packages").symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "without links"):
            tools.Tools(self.root, {})

    @patch.object(tools, "run")
    @patch.object(tools, "urlopen")
    def test_python_installs_the_pinned_archive_and_finds_the_interpreter(self, fetch, run):
        installer = self.python_installer()
        mirror = installer.cache / "python-build-standalone"
        exe = self.root / "data/artpipe/comfy/python" / PYTHON_TARGET / "bin" / "python3.12"

        def uv(*args):
            if "install" in args:
                exe.parent.mkdir(parents=True)
                exe.write_bytes(b"interpreter")
                return ""
            if "find" in args:
                return str(exe)
            return "Python 3.12.11"

        run.side_effect = uv
        fetch.return_value = response(b"cpython")
        self.assertEqual(installer.python(), exe)
        self.assertEqual(fetch.call_args.args[0].full_url, PYTHON_URL)
        self.assertEqual([call.args for call in run.call_args_list],
                         [("uv", "python", "install", "--no-bin", "--mirror", mirror.as_uri(), "3.12.11"),
                          ("uv", "python", "find", "--managed-python", "--no-project", "3.12.11"),
                          (exe, "-I", "-V")])

    @patch.object(tools, "run")
    @patch.object(tools, "urlopen")
    def test_an_installed_interpreter_is_reused_without_a_download(self, fetch, run):
        exe = self.pinned_directory() / "bin" / "python3.12"
        exe.parent.mkdir()
        exe.write_bytes(b"interpreter")
        run.side_effect = [str(exe), "Python 3.12.11"]
        self.assertEqual(self.python_installer().python(), exe)
        fetch.assert_not_called()
        self.assertEqual([call.args for call in run.call_args_list],
                         [("uv", "python", "find", "--managed-python", "--no-project", "3.12.11"),
                          (exe, "-I", "-V")])

    @patch.object(tools, "run", return_value="Python 3.12.16")
    @patch.object(tools, "urlopen")
    def test_new_worker_python_installs_from_its_archive_without_uv(self, fetch, run):
        archive = bundle("python", {"bin/python3.12": b"worker"})
        row = pin(archive, version="3.12.16", folder="python", executable="bin/python3.12")
        installer = tools.Tools(self.root, {"archives": {"worker_python": row}})
        old = self.pinned_directory() / "bin/python3.12"
        old.parent.mkdir()
        old.write_bytes(b"comfy")
        fetch.return_value = response(archive)

        exe = installer.python("worker_python")
        self.assertEqual(exe.read_bytes(), b"worker")
        self.assertEqual(exe.relative_to(old.parents[2]).as_posix(),
                         "cpython-3.12.16-linux-x86_64-gnu/bin/python3.12")
        self.assertEqual(old.read_bytes(), b"comfy")
        self.assertEqual(installer.python("worker_python"), exe)
        fetch.assert_called_once()
        run.assert_called_once()
        self.assertEqual(run.call_args.args[1:], ("-I", "-V"))

    @patch.object(tools, "run")
    def test_an_interpreter_outside_the_pinned_directory_is_rejected(self, run):
        self.pinned_directory()
        stray = self.root / "elsewhere" / "python3.12"
        stray.parent.mkdir()
        stray.write_bytes(b"interpreter")
        run.side_effect = [str(stray), "Python 3.12.11"]
        with self.assertRaisesRegex(ValueError, "pinned root-local Python"):
            self.python_installer().python()

    @patch.object(tools, "run")
    def test_uv_must_report_an_interpreter_that_is_actually_there(self, run):
        missing = self.pinned_directory() / "bin" / "python3.12"
        run.side_effect = [str(missing), "Python 3.12.11"]
        with self.assertRaises(FileNotFoundError):
            self.python_installer().python()

    @patch.object(setup.probe, "nvidia", return_value=[])
    def test_cpu_only_and_non_cuda_device(self, nvidia):
        info = setup.hardware(self.root, self.root)
        self.assertTrue(info["cpu_only"])
        device = self.root / "display"
        device.mkdir()
        for key, value in {"class": "0x030000", "vendor": "0x1002",
                           "mem_info_vram_total": str(4096 << 20)}.items():
            (device / key).write_text(value)
        info = setup.hardware(self.root, self.root)
        self.assertEqual(info["devices"], [{"vendor": "AMD", "vram_mib": 4096}])

    @patch.object(setup.probe, "nvidia")
    def test_hardware_deduplicates_sysfs_nvidia_and_keeps_other_vendors(self, nvidia):
        nvidia.return_value = [{"id": "cuda:0", "name": "Fixture CUDA Adapter", "type": "cuda",
                                "vendor": "NVIDIA", "vram_mib": 12288}]
        card = {"id": "cuda:0", "name": "Fixture CUDA Adapter", "type": "cuda",
                "vendor": "NVIDIA", "vram_mib": 12288}

        def sysfs(folder, vendor):
            pci = self.root / folder
            device = pci / "0000:01:00.0"
            device.mkdir(parents=True)
            (device / "class").write_text("0x030000")
            (device / "vendor").write_text(vendor + "\n")
            (device / "mem_info_vram_total").write_text(str(4096 * 2**20))
            return pci

        info = setup.hardware(self.root, sysfs("dup", "0x10de"))
        self.assertEqual(info["devices"], [card])
        info = setup.hardware(self.root, sysfs("amd", "0x1002"))
        self.assertEqual(info["devices"], [card, {"vendor": "AMD", "vram_mib": 4096}])

    @patch.object(setup.probe, "nvidia", return_value=[])
    def test_hardware_apu_gtt_row_reports_shared_pool_and_carveout(self, nvidia):
        apu = self.root / "apu"
        device = apu / "0000:01:00.0"
        device.mkdir(parents=True)
        (device / "class").write_text("0x030000")
        (device / "vendor").write_text("0x1002")
        (device / "mem_info_vram_total").write_text(str(512 * 2**20))
        (device / "mem_info_gtt_total").write_text(str(65536 * 2**20))
        info = setup.hardware(self.root, apu)
        self.assertEqual(info["devices"], [{"vendor": "AMD", "vram_mib": 65536, "gtt_mib": 65536,
                                            "shared_memory": True, "carveout_vram_mib": 512}])
        self.assertIn("shared-memory", info["support"]["gpu_note"])

        pooled = self.root / "pooled"
        device = pooled / "0000:02:00.0"
        device.mkdir(parents=True)
        (device / "class").write_text("0x030000")
        (device / "vendor").write_text("0x1002")
        (device / "mem_info_gtt_total").write_text(str(30720 * 2**20))
        info = setup.hardware(self.root, pooled)
        self.assertEqual(info["devices"], [{"vendor": "AMD", "vram_mib": 30720, "gtt_mib": 30720,
                                            "shared_memory": True}])

    @patch.object(setup.probe, "nvidia", return_value=[])
    def test_hardware_device_without_memory_files_reports_none_vram(self, nvidia):
        pci = self.root / "silent"
        device = pci / "0000:01:00.0"
        device.mkdir(parents=True)
        (device / "class").write_text("0x030000")
        (device / "vendor").write_text("0x8086")
        info = setup.hardware(self.root, pci)
        self.assertEqual(info["devices"], [{"vendor": "Intel", "vram_mib": None}])

    @patch.object(setup.probe, "nvidia", return_value=[])
    def test_hardware_support_level_follows_vendor_backend_map(self, nvidia):
        for name, vendor_id, vendor, level in (("amd", "0x1002", "AMD", "untested"),
                                               ("intel", "0x8086", "Intel", "untested"),
                                               ("nvidia", "0x10de", "NVIDIA", "tested")):
            pci = self.root / name
            device = pci / "0000:01:00.0"
            device.mkdir(parents=True)
            (device / "class").write_text("0x030000")
            (device / "vendor").write_text(vendor_id)
            (device / "mem_info_vram_total").write_text(str(4096 * 2**20))
            info = setup.hardware(self.root, pci)
            self.assertEqual(info["devices"], [{"vendor": vendor, "vram_mib": 4096}])
            self.assertIn("support", info)
            self.assertEqual(info["support"]["gpu"], level)

    @patch.object(setup.probe, "nvidia", return_value=[])
    def test_hardware_unified_memory_classification_boundaries(self, nvidia):
        # A pool counts as shared when the carve-out is at most 2048 MiB and GTT exceeds twice it.
        cases = (
            ("apu-limit", "0x1002", 2048, 8192,
             {"vendor": "AMD", "vram_mib": 8192, "gtt_mib": 8192, "shared_memory": True,
              "carveout_vram_mib": 2048}),
            ("above-limit", "0x8086", 2049, 8192, {"vendor": "Intel", "vram_mib": 2049}),
            ("double-pool", "0x1002", 1024, 2560,
             {"vendor": "AMD", "vram_mib": 2560, "gtt_mib": 2560, "shared_memory": True,
              "carveout_vram_mib": 1024}),
        )
        for name, vendor, vram_mib, gtt_mib, expected in cases:
            pci = self.root / name
            device = pci / "0000:01:00.0"
            device.mkdir(parents=True)
            (device / "class").write_text("0x030000")
            (device / "vendor").write_text(vendor)
            (device / "mem_info_vram_total").write_text(str(vram_mib * 2**20))
            (device / "mem_info_gtt_total").write_text(str(gtt_mib * 2**20))
            info = setup.hardware(self.root, pci)
            self.assertEqual(info["devices"], [expected], name)

    def test_hardware_apple_silicon_skipped_when_other_cards_detected(self):
        pci = self.root / "pci"
        device = pci / "0000:01:00.0"
        device.mkdir(parents=True)
        (device / "class").write_text("0x030000")
        (device / "vendor").write_text("0x1002")
        (device / "mem_info_vram_total").write_text(str(4096 * 2**20))
        mps = [{"id": "mps:0", "type": "mps", "vendor": "Apple", "vram_mib": 16384, "shared_memory": True}]
        with (patch.object(setup.sys, "platform", "darwin"),
              patch.object(setup.platform, "machine", return_value="arm64"),
              patch.object(setup.probe, "nvidia", return_value=[]),
              patch.object(setup.probe, "apple_silicon", return_value=mps) as fallback):
            info = setup.hardware(self.root, pci)
        fallback.assert_not_called()
        self.assertEqual(info["devices"], [{"vendor": "AMD", "vram_mib": 4096}])

    def test_hardware_apple_silicon_fallback_without_cards(self):
        pci = self.root / "pci"
        pci.mkdir()
        mps = [{"id": "mps:0", "type": "mps", "vendor": "Apple", "vram_mib": 16384, "shared_memory": True}]
        with (patch.object(setup.sys, "platform", "darwin"),
              patch.object(setup.platform, "machine", return_value="arm64"),
              patch.object(setup.probe, "nvidia", return_value=[]),
              patch.object(setup.probe, "apple_silicon", return_value=mps) as fallback):
            info = setup.hardware(self.root, pci)
        fallback.assert_called_once_with(ram_mib=info["ram_mib"])
        self.assertEqual(info["devices"], mps)
        self.assertFalse(info["cpu_only"])

    def test_existing_comfy_drift_never_overwritten(self):
        (self.root / "comfyui").mkdir()
        manager = Mock()
        manager.verify.return_value = {"ok": False, "drift": {"node": "edited"}}
        with self.assertRaisesRegex(ValueError, "edited"):
            setup.comfy(manager, self.root, self.dest)
        manager.bootstrap.assert_not_called()

    def test_an_older_comfy_is_kept_and_the_update_is_offered(self):
        (self.root / "comfyui").mkdir()
        manager = Mock()
        manager.verify.return_value = {"ok": True, "python_in_root": True, "installed": {"extra_model_paths_sha256": "x"},
                                       "update": {"installed": "1.0", "pinned": "2.0"}}
        with contextlib.redirect_stderr(io.StringIO()) as events:
            setup.comfy(manager, self.root, self.dest)
        self.assertEqual(json.loads(events.getvalue())["update"], {"installed": "1.0", "pinned": "2.0"})
        manager.bootstrap.assert_not_called()

    @patch.object(setup.subprocess, "run")
    def test_model_cli_uses_target_home_and_propagates_problem(self, invoke):
        invoke.return_value = Mock(returncode=1, stdout='{"ok":false,"detail":"incomplete model"}')
        with self.assertRaisesRegex(RuntimeError, "incomplete model"):
            setup.models(self.root, "install", "upscale")
        self.assertEqual(invoke.call_args.args[0], [str(ROOT / "art"), "install", "upscale"])
        self.assertEqual(invoke.call_args.kwargs["env"]["ARTPIPE_HOME"], str(self.root))

    def test_environment_strips_ambient_uv_and_python_variables(self):
        ambient = {"UV_TOOLCHAIN": "ambient", "VIRTUAL_ENV": "/tmp/ambient-venv",
                   "PYTHONPATH": "/tmp/ambient", "PYTHONHOME": "/tmp/ambient-home",
                   "UNRELATED_AMBIENT_SETTING": "keep"}
        with patch.dict(os.environ, ambient):
            before = os.environ.copy()
            manager = Mock()
            manager.environment.return_value = {"MANAGER_SUPPLIED_SETTING": "from-manager"}
            with setup.environment(self.root, manager):
                for var in ("UV_TOOLCHAIN", "VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
                    self.assertNotIn(var, os.environ)
                self.assertEqual(os.environ["UNRELATED_AMBIENT_SETTING"], "keep")
                self.assertEqual(os.environ["MANAGER_SUPPLIED_SETTING"], "from-manager")
            self.assertEqual(dict(os.environ), before)

    @patch.object(setup.sys, "platform", "win32")
    def test_manual_fallback_does_not_install(self):
        result = setup.command([], root=self.root)
        self.assertFalse(result["ok"])
        self.assertEqual(result["guide"], "docs/artpipe/SETUP-WINDOWS.md")
        self.assertIn("Blender", " ".join(result["manual_steps"]))
        self.assertEqual(list(self.root.iterdir()), [])

    @patch.object(setup.sys, "platform", "linux")
    @patch.object(setup.platform, "libc_ver", lambda: ("glibc", "2.39"))
    @patch.object(setup, "hardware", return_value={"os": "linux", "arch": "x86_64"})
    def test_standalone_media_repair_without_git(self, hardware):
        manager = Mock()
        manager.environment.return_value = {}
        with (patch.dict(sys.modules, comfy_env=manager), patch.object(setup.shutil, "which", return_value=None),
              patch.object(setup, "install", return_value={"ok": True}) as install):
            result = setup.command(["ffmpeg", "blender"], root=self.root)
            self.assertTrue(result["ok"], result)
            self.assertIn("Git", setup.command(["comfy"], root=self.root)["error"])
            install.assert_called_once()

    def test_setup_reuses_installed_ffmpeg_without_fetching_uv(self):
        row = setup.pins()["archives"]["ffmpeg"]
        dest = self.root / "packages/ffmpeg"
        files = [row["executable"], row.get("probe", "bin/ffprobe")]
        for name in files:
            executable = dest / name
            executable.parent.mkdir(parents=True, exist_ok=True)
            executable.write_bytes(b"already installed")
        tools.stamp(dest, row["sha256"], files)
        with (patch.object(tools, "urlopen", side_effect=ConnectionResetError("offline")) as network,
              patch.object(tools, "run", return_value=f"ffmpeg version {row['version']}") as launch,
              contextlib.redirect_stderr(io.StringIO())):
            report = setup.command(["ffmpeg"], root=self.root)
        self.assertTrue(report["ok"], report)
        self.assertEqual([stage["stage"] for stage in report["stages"]], ["ffmpeg"])
        launch.assert_called_once_with(dest / row["executable"], "-version")
        network.assert_not_called()

    @patch.object(setup.sys, "platform", "linux")
    @patch.object(setup.platform, "libc_ver", lambda: ("glibc", "2.39"))
    @patch.object(setup, "hardware", return_value={"os": "linux", "arch": "x86_64"})
    @patch.object(setup, "models")
    @patch.object(setup, "Tools")
    def test_setup_runs_only_selected_stages_and_reuses_comfy(self, cls, models, hardware):
        manager = Mock()
        manager.environment.return_value = {}
        manager.bootstrap.return_value = {"ok": True}
        manager.verify.return_value = {"ok": True, "python_in_root": True,
                                       "installed": {"extra_model_paths_sha256": "pinned"}}
        models.return_value = {"installed": ["fixture"], "ready": True}
        tool = cls.return_value
        tool.packages = self.root
        tool.transferred = 0
        with (patch.dict(sys.modules, comfy_env=manager), patch.object(setup.shutil, "which", return_value="git"),
              patch.object(setup.shutil, "disk_usage", return_value=Mock(free=20 * 2**30)),
              contextlib.redirect_stderr(io.StringIO()) as events):
            result = setup.command(["comfy"], root=self.root)
            self.assertTrue(result["ok"], result)
            self.assertEqual([row["stage"] for row in result["stages"]], ["uv", "python", "comfy"])
            tool.binary.assert_called_once_with("uv")
            tool.worker.assert_not_called()
            models.assert_not_called()
            manager.bootstrap.assert_called_once_with(self.root, tool.python.return_value)
            (self.root / "comfyui").mkdir()
            result = setup.command(["comfy"], ["upscale"], self.root)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["installed"], ["fixture"])
            self.assertEqual(result["stages"][-2]["estimated_peak_additional_bytes"], 0)
            models.assert_called_once_with(self.root, "install", "--no-register-model-paths", "upscale")
            manager.verify.assert_called_once_with(self.root, details=True)
            self.assertTrue(all("stage" in json.loads(line) for line in events.getvalue().splitlines()))

    def test_stage_free_space_is_rechecked_before_installing(self):
        lock = json.loads((ROOT / "setup.lock.json").read_text())
        tool = Mock(transferred=0, packages=self.root)
        manager = Mock()
        report = {"stages": []}
        with (patch.object(setup, "Tools", return_value=tool),
              patch.object(setup.shutil, "disk_usage",
                           side_effect=[Mock(free=20 * 2**30), Mock(free=2**20)]),
              contextlib.redirect_stderr(io.StringIO()),
              self.assertRaisesRegex(OSError, "Stage ffmpeg needs about")):
            setup.install(self.root, manager, {"blender", "ffmpeg"}, (), report, lock)
        tool.binary.assert_called_once_with("blender")
        tool.python.assert_not_called()
        self.assertEqual(report["stage"], "ffmpeg")
        self.assertEqual(report["stage_space"]["estimated_peak_additional_bytes"], lock["stage_space_mib"]["ffmpeg"] * 2**20)

    def test_setup_uses_the_frozen_comfy_python_and_the_new_worker_python(self):
        lock = json.loads((ROOT / "setup.lock.json").read_text())
        tool = Mock(transferred=0, packages=self.root)
        tool.python.side_effect = {"python": "comfy-python", "worker_python": "worker-python"}.__getitem__
        manager = Mock()
        manager.bootstrap.return_value = {"ok": True}
        with (patch.object(setup, "Tools", return_value=tool),
              patch.object(setup.shutil, "disk_usage", return_value=Mock(free=20 * 2**30)),
              contextlib.redirect_stderr(io.StringIO())):
            report = setup.install(self.root, manager, {"comfy", "audioqa"}, (), {"stages": []}, lock)
        self.assertTrue(report["ok"])
        manager.bootstrap.assert_called_once_with(self.root, "comfy-python")
        tool.worker.assert_called_once_with("audioqa", "worker-python")

    def test_cad_worker_omits_custom_wood_without_omitting_other_maps(self):
        lock = {"environments": {"cad": {"requirements": "workflows/artpipe/setup/cad.txt", "venv": ".venv"}}}
        python = Path(sys.executable).resolve()
        assets = Path("lib/python3.12/site-packages/threejs_materials/pbr_properties/_assets")

        def fake_uv(*args):
            if args[1] == "venv":
                entry = Path(args[-1]) / "bin/python"
                entry.parent.mkdir(parents=True)
                entry.symlink_to(python)
                return
            site = Path(args[4]).parents[1]
            for name in ("ash", "walnut", "paper", "_brush"):
                folder = site / assets / name
                folder.mkdir(parents=True)
                (folder / "normal.png").write_bytes(b"fixture")
            metadata = site / assets.parents[2] / "threejs_materials-1.2.5.dist-info/METADATA"
            metadata.parent.mkdir()
            metadata.write_text("fixture")

        tool = tools.Tools(self.root, lock)
        with patch.object(tools, "run", side_effect=fake_uv) as run:
            tool.worker("cad", python)
            tool.worker("cad", python)
        self.assertEqual(run.call_count, 2)
        installed = self.root / "packages/cad/.venv" / assets
        self.assertEqual({path.name for path in installed.iterdir()}, {"paper", "_brush"})

    def test_every_archive_and_worker_is_pinned(self):
        lock = json.loads((ROOT / "setup.lock.json").read_text())
        for row in lock["archives"].values():
            self.assertTrue(row["license"] and row["bytes"] > 0 and row["url"].startswith("https://"))
            key = "sha512" if "sha512" in row else "sha256"
            self.assertEqual(len(bytes.fromhex(row[key])), hashlib.new(key).digest_size)
        for env in lock["environments"].values():
            for line in (ROOT / env["requirements"]).read_text().splitlines():
                if not line.startswith("#"):
                    self.assertRegex(line, r"^\S+(==[^ ]+| @ https://\S+) --hash=sha256:[a-f0-9]{64}  # [0-9]+ \S")

    def test_setup_failures_give_plain_message_and_next_command(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with patch.object(setup, "Tools") as mock_tools:
                mock_tools.return_value.packages = self.root
                mock_tools.return_value.transferred = 0
                mock_tools.return_value.binary.side_effect = ConnectionResetError(104, "Connection reset by peer")
                net = setup.command(["ffmpeg"], (), self.root)
            self.assertFalse(net["ok"])
            self.assertIn("Download failed", net["error"])
            self.assertIn("next", net)
            self.assertIn("./art setup", net["next"])

            with patch.object(setup, "Tools") as mock_tools:
                mock_tools.return_value.packages = self.root
                mock_tools.return_value.transferred = 0
                mock_tools.return_value.binary.side_effect = KeyboardInterrupt()
                interrupted = setup.command(["ffmpeg"], (), self.root)
            self.assertFalse(interrupted["ok"])
            self.assertIn("interrupted", interrupted["error"].lower())
            self.assertIn("next", interrupted)
            self.assertIn("./art setup", interrupted["next"])

            with patch.object(setup.shutil, "disk_usage", return_value=Mock(free=1)):
                low = setup.command(["ffmpeg"], (), self.root)
            self.assertFalse(low["ok"])
            self.assertIn("next", low)

            bad = setup.command(["not-a-stage"], (), self.root)
            self.assertFalse(bad["ok"])
            self.assertIn("comfy", bad["error"])
            self.assertIn("cli", bad["error"])
            self.assertIn("next", bad)

    def test_the_rerun_command_is_one_that_setup_accepts(self):
        self.assertEqual(setup._rerun_cmd({"ffmpeg", "comfy"}, ()), "./art setup --tools --stage comfy --stage ffmpeg")
        self.assertEqual(setup._rerun_cmd({"comfy"}, ["--job", "a b"]), "./art setup --job 'a b'")

    def test_the_cli_stage_has_the_versions_of_the_comfyui_environment(self):
        def pins(path):
            return dict(line.split()[0].split("==") for line in (ROOT / path).read_text().splitlines() if "==" in line and line[0] not in "#-")
        small, full = pins("workflows/artpipe/setup/cli.txt"), pins("comfyui.requirements.txt")
        full["opencv-python-headless"] = full["opencv-python"]
        self.assertEqual(small, {name: full.get(name) for name in small})

    def test_cli_stage_installs_without_comfy(self):
        lock = json.loads((ROOT / "setup.lock.json").read_text())
        tool = Mock(transferred=0, packages=self.root)
        tool.python.return_value = "worker-python"
        manager = Mock()
        with (patch.object(setup, "Tools", return_value=tool),
              patch.object(setup.shutil, "disk_usage", return_value=Mock(free=2 * 2**30)),
              contextlib.redirect_stderr(io.StringIO())):
            report = setup.install(self.root, manager, {"cli"}, (), {"stages": []}, lock)
        self.assertTrue(report["ok"])
        self.assertEqual([row["stage"] for row in report["stages"]], ["uv", "worker_python", "cli"])
        tool.worker.assert_called_once_with("cli", "worker-python")
        manager.bootstrap.assert_not_called()
