from io import BytesIO
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import install_unirig as install


class UniRigInstallTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.package = self.root / "packages" / "unirig"
        self.source = self.package / "source"
        self.python = self.package / ".venv" / "bin" / "python"
        self.weights = self.root / "models" / "example.ckpt"
        self.registry = self.source / "src/model/parse_encoder.py"

    def test_download_reuses_valid_files_and_never_replaces_a_bad_existing_file(self):
        file = self.root / "fixture.bin"
        file.write_bytes(b"abc")
        digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        with patch.object(install.urllib.request, "urlopen", side_effect=AssertionError("unexpected fetch")):
            install.download("https://example.invalid/tool", file, digest)
            with self.assertRaises(ValueError) as raised:
                install.download("https://example.invalid/tool", file, "b"*64)
        self.assertEqual(str(raised.exception), f"Unexpected digest for {file}. Move it aside before installing.")
        self.assertEqual(file.read_bytes(), b"abc")

    def test_download_writes_atomically_with_a_bounded_copy_and_cleans_failed_staging(self):
        file = self.package / "nested" / "fixture.bin"
        digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        url = "https://example.invalid/tool"
        with (
            patch.object(install.urllib.request, "urlopen", return_value=BytesIO(b"wrong")) as open_url,
            patch.object(install.shutil, "copyfileobj", wraps=shutil.copyfileobj) as copy,
        ):
            with self.assertRaisesRegex(ValueError, "^Unexpected digest from https://example.invalid/tool$"):
                install.download(url, file, digest)
        open_url.assert_called_once_with(url, timeout=180)
        self.assertEqual(copy.call_args.kwargs, {"length": 1 << 20})
        self.assertEqual(list(file.parent.iterdir()), [])
        with patch.object(install.urllib.request, "urlopen", return_value=BytesIO(b"abc")):
            install.download(url, file, digest)
        self.assertEqual(file.read_bytes(), b"abc")
        self.assertEqual([member.name for member in file.parent.iterdir()], [file.name])

    def test_prepare_keeps_every_other_line_stable_and_handles_repeat_install(self):
        self.registry.parent.mkdir(parents=True)
        original = "head\nPTV3 first\nsecond Ptv3\n\n  ptv3 third\n tail ptV3\nfinish"
        kept = "head\n\nfinish"
        self.registry.write_text(original)
        install.prepare(self.source)
        self.assertEqual(self.registry.read_text(), kept)
        install.prepare(self.source)
        self.assertEqual(self.registry.read_text(), kept)
        self.registry.write_text("head\nptv3\nfinish\n")
        with self.assertRaisesRegex(ValueError, "^Unexpected encoder registry in UniRig source$"):
            install.prepare(self.source)
        self.assertEqual(self.registry.read_text(), "head\nptv3\nfinish\n")

    def test_entrypoint_refuses_wrong_host_or_insufficient_space_before_downloading(self):
        scenarios = [("darwin", "x86_64", 5 << 30, RuntimeError, "The pinned torch-cluster wheel needs Linux x86_64"),
                     ("linux", "aarch64", 5 << 30, RuntimeError, "The pinned torch-cluster wheel needs Linux x86_64"),
                     ("linux", "x86_64", (4 << 30)-1, OSError, "Reserve at least 4 GiB for UniRig and the uv tool environment")]
        for platform, machine, free, error, message in scenarios:
            with (
                self.subTest(platform=platform, machine=machine, free=free),
                patch.object(install.sys, "platform", platform),
                patch.object(install.os, "uname", return_value=SimpleNamespace(machine=machine)),
                patch.object(install, "runtime_home", self.root),
                patch.object(install.rigging, "runtime", return_value=(self.python, self.source, self.weights)),
                patch.object(install.shutil, "disk_usage", return_value=SimpleNamespace(free=free)),
                patch.object(install, "download") as download,
                self.assertRaisesRegex(error, message),
            ):
                install.main()
            download.assert_not_called()

    def test_entrypoint_stages_archive_and_installs_cpu_dependencies_with_pinned_python(self):
        registry_text = b"ptv3 one\nptv3 two\nptv3 three\nptv3 four\nKEEP\n"
        archive = self.package / "unirig.tar.gz"
        revision = "fixture-revision"
        self.package.mkdir(parents=True)
        with tarfile.open(archive, "w:gz") as tar:
            registry_member = tarfile.TarInfo(f"UniRig-{revision}/src/model/parse_encoder.py")
            registry_member.size = len(registry_text)
            tar.addfile(registry_member, BytesIO(registry_text))

        def uv(args, **kwargs):
            self.assertTrue(kwargs["check"])
            if args[1] == "venv":
                self.python.parent.mkdir(parents=True, exist_ok=True)
                self.python.touch()

        extract = tarfile.TarFile.extractall
        with (
            patch.object(install, "runtime_home", self.root),
            patch.object(install.os, "uname", return_value=SimpleNamespace(machine="x86_64")),
            patch.object(install.rigging, "runtime", return_value=(self.python, self.source, self.weights)),
            patch.object(install.rigging, "SOURCE_REV", revision),
            patch.object(install.rigging, "MODEL", "https://example.invalid/skeleton.ckpt"),
            patch.object(install.rigging, "WEIGHTS", "e"*64),
            patch.object(install.shutil, "disk_usage", return_value=SimpleNamespace(free=4 << 30)) as disk,
            patch.object(install.tarfile.TarFile, "extractall", autospec=True, side_effect=extract) as extraction,
            patch.object(install, "download") as download,
            patch.object(install.subprocess, "run", side_effect=uv) as commands,
            patch.object(install.sys, "version_info", (3, 12, 4)),
        ):
            install.main()
            self.assertEqual(self.registry.read_bytes(), b"KEEP\n")
            install.main()
            self.python.unlink()
            with patch.object(install.sys, "version_info", (3, 13, 1)):
                install.main()
        expected_downloads = [
            ("https://codeload.github.com/VAST-AI-Research/UniRig/tar.gz/fixture-revision", archive,
             "ebdda5907b520b6ccfa0524f5050c7141475d203289052e9c39024fae039c1a1"),
            ("https://example.invalid/skeleton.ckpt", self.weights, "e"*64),
        ]
        self.assertEqual([call.args for call in disk.call_args_list], [(self.root,)]*3)
        self.assertEqual([call.args for call in download.call_args_list], expected_downloads*3)
        extraction.assert_called_once()
        self.assertEqual(extraction.call_args.kwargs, {"filter": "data"})
        self.assertEqual(Path(extraction.call_args.args[1]).parent, self.package)
        self.assertEqual({p.name for p in self.package.iterdir()}, {"unirig.tar.gz", "source", ".venv"})
        pip = ["uv", "pip", "install", "--python", self.python, "--link-mode", "hardlink",
               "--extra-index-url", "https://download.pytorch.org/whl/cpu", "-r",
               install.rigging.ROOT / "workflows/artpipe/unirig-requirements.txt"]
        self.assertEqual([call.args[0] for call in commands.call_args_list],
                         [["uv", "venv", "--python", sys.executable, self.package / ".venv"], pip, pip,
                          ["uv", "venv", "--python", "3.12", self.package / ".venv"], pip])
        for call in commands.call_args_list:
            env = call.kwargs["env"]
            self.assertEqual(env["UV_CACHE_DIR"], str(self.root / "data/artpipe/cache/uv"))
            self.assertEqual(env["UV_PYTHON_DOWNLOADS"], "never")
            self.assertEqual(env["TMPDIR"], str(self.package))
