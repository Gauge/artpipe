from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from stat import S_IMODE
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import install_gapkit as install


class GapkitInstallerTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.output = self.root / "ready"

    def test_fetch_copies_bytes_and_checks_the_digest(self):
        digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        url = "https://example.invalid/archive.tar"
        with patch.object(install, "urlopen", return_value=BytesIO(b"abc")) as open_url:
            result = install.fetch(self.root, "archive.tar", url, digest)
        open_url.assert_called_once_with(url, timeout=120)
        self.assertEqual(result, self.root / "archive.tar")
        self.assertEqual(result.read_bytes(), b"abc")
        with patch.object(install, "urlopen", return_value=BytesIO(b"wrong")):
            with self.assertRaises(ValueError) as raised:
                install.fetch(self.root, "archive.tar", url, digest)
        self.assertEqual(str(raised.exception), f"Checksum mismatch for {url}")

    def test_fontatlas_build_uses_pinned_sources_and_installs_both_licenses(self):
        source = self.root / "msdf-atlas-gen-1.3"
        source.mkdir()
        build = self.root / "build"

        def run(args, **kwargs):
            if args[0] == "tar":
                folder = args[-1]
                self.assertTrue(folder.is_dir())
                (folder / "LICENSE").write_text("Atlas license" if folder == source else "Generator license")
            if args[1] == "--build":
                (build / "bin").mkdir(parents=True)
                (build / "bin/msdf-atlas-gen").write_bytes(b"built atlas tool")
            return subprocess.CompletedProcess(args, 0)

        with (
            patch.object(install, "fetch", side_effect=lambda tmp, name, url, digest: tmp / name) as fetch,
            patch.object(install.subprocess, "run", side_effect=run) as invoke,
        ):
            install.fontatlas(self.root, self.output)
        self.assertEqual([call.args for call in fetch.call_args_list], [
            (self.root, "atlas.tar.gz", "https://codeload.github.com/Chlumsky/msdf-atlas-gen/tar.gz/refs/tags/v1.3",
             "5d3d58e8bc92836baf23ce3a80ef79cc4c2d022fb86b7f160b11cc06cd62fe78"),
            (self.root, "gen.tar.gz", "https://codeload.github.com/Chlumsky/msdfgen/tar.gz/85e8b3d47b3d1a42e4a5ebda0a24fb1cc2e669e0",
             "a9f030c0a7dee46e1829f98a31efd142249177ad05dcb6dad7661de8d6b8ef04"),
        ])
        self.assertEqual([call.args[0] for call in invoke.call_args_list], [
            ["tar", "-xf", self.root / "atlas.tar.gz", "--strip-components=1", "-C", source],
            ["tar", "-xf", self.root / "gen.tar.gz", "--strip-components=1", "-C", source / "msdfgen"],
            ["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DMSDF_ATLAS_USE_VCPKG=OFF",
             "-DMSDF_ATLAS_USE_SKIA=OFF", "-DMSDF_ATLAS_NO_ARTERY_FONT=ON", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"],
            ["cmake", "--build", build, "-j4"],
        ])
        for call in invoke.call_args_list:
            self.assertTrue(call.kwargs["check"])
            self.assertIs(call.kwargs["stdout"], sys.stderr)
            if call.args[0][0] == "cmake":
                self.assertEqual(call.kwargs["env"]["TMPDIR"], str(self.root))
        self.assertEqual({path.name: path.read_bytes() for path in self.output.iterdir()}, {
            "msdf-atlas-gen": b"built atlas tool", "LICENSE-atlas.txt": b"Atlas license",
            "LICENSE-msdfgen.txt": b"Generator license",
        })

    def test_rhubarb_release_and_coacd_wheel_unpack_installed_paths_and_modes(self):
        rhubarb = self.root / "fixture.zip"
        with ZipFile(rhubarb, "w") as archive:
            archive.writestr("Rhubarb-Lip-Sync-1.14.0-Linux/rhubarb", b"fixture binary")
            archive.writestr("Rhubarb-Lip-Sync-1.14.0-Linux/res/licenses.txt", b"license")
        with patch.object(install, "fetch", return_value=rhubarb) as fetch:
            install.lipsync(self.root, self.output)
        fetch.assert_called_once_with(
            self.root, "rhubarb.zip", "https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v1.14.0/"
            "Rhubarb-Lip-Sync-1.14.0-Linux.zip", "a9a9074862cff47b2d59b8bf399a678a3b0b74f9452ad6ad94cb292913dd8667")
        self.assertEqual((self.output / "rhubarb").read_bytes(), b"fixture binary")
        self.assertEqual(S_IMODE((self.output / "rhubarb").stat().st_mode), 0o755)
        self.assertEqual((self.output / "res/licenses.txt").read_bytes(), b"license")

        wheel = self.root / "fixture.whl"
        with ZipFile(wheel, "w") as archive:
            archive.writestr("coacd/lib_coacd.so", b"fixture library")
            archive.writestr("coacd/__init__.py", b"fixture package")
        out = self.root / "coacd"
        with patch.object(install, "fetch", return_value=wheel) as fetch:
            install.collision(self.root, out)
        fetch.assert_called_once_with(
            self.root, "coacd.whl", "https://files.pythonhosted.org/packages/88/7c/"
            "ec7edfc77c48fe97434ae813eca7614103289105bb546952ed9a0a266ce8/"
            "coacd-1.0.14-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "6c135b717af096523bbebf1fd8d326e8950c024237fe9806ad46dedd8b4c31f0")
        self.assertEqual((out / "coacd/lib_coacd.so").read_bytes(), b"fixture library")
        self.assertEqual(S_IMODE((out / "coacd/lib_coacd.so").stat().st_mode), 0o755)
        self.assertEqual((out / "coacd/__init__.py").read_bytes(), b"fixture package")

    def test_entrypoint_installs_once_via_temporary_stage_and_reports_json(self):
        self.assertEqual(install.TOOLS, {
            "fontatlas": (install.fontatlas, "msdf-atlas-gen-1.3"),
            "lipsync": (install.lipsync, "Rhubarb-Lip-Sync-1.14.0-Linux"),
            "collision": (install.collision, "coacd-1.0.14"),
        })
        base = self.root / "runtime" / "gapkit"
        stages = []

        def builder(tmp, output):
            self.assertEqual((tmp.parent, output), (base, tmp / "ready"))
            stages.append(tmp)
            output.mkdir()
            (output / "binary").write_bytes(b"installed")

        stdout, stderr = StringIO(), StringIO()
        with (
            patch.object(sys, "argv", ["install_gapkit", "fontatlas"]),
            patch.object(install.platform, "system", return_value="Linux"),
            patch.object(install.platform, "machine", return_value="x86_64"),
            patch.object(install, "runtime_path", return_value=base) as runtime_path,
            patch.object(install.shutil, "disk_usage", return_value=SimpleNamespace(free=23*(2**20))),
            patch.dict(install.TOOLS, {"fontatlas": (builder, "installed")}),
            redirect_stdout(stdout), redirect_stderr(stderr),
        ):
            install.main()
            target = base / "installed"
            self.assertEqual((target / "binary").read_bytes(), b"installed")
            self.assertEqual(len(stages), 1)
            self.assertFalse(stages[0].exists())
            self.assertEqual(stdout.getvalue(), f'{{"ok":true,"path":"{target.as_posix()}"}}\n')
            self.assertEqual(stderr.getvalue(), f"23 MiB available under {base}\n")
            with self.assertRaises(SystemExit) as raised:
                install.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(f"Already present: {target}", stderr.getvalue())
            self.assertEqual(len(stages), 1)
        self.assertEqual([call.args for call in runtime_path.call_args_list], [("packages/gapkit",)]*2)

    def test_entrypoint_refuses_unsupported_machine_or_os_before_creating_paths(self):
        for system, machine in [("Darwin", "x86_64"), ("Linux", "aarch64")]:
            stderr = StringIO()
            with (
                patch.object(sys, "argv", ["install_gapkit", "lipsync"]),
                patch.object(install.platform, "system", return_value=system),
                patch.object(install.platform, "machine", return_value=machine),
                patch.object(install, "runtime_path", side_effect=AssertionError("entered install")),
                redirect_stderr(stderr),
            ):
                with self.assertRaises(SystemExit) as raised:
                    install.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("These pins target Linux x86-64", stderr.getvalue())
