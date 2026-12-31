from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))


class ColourInstallerTests(unittest.TestCase):
    def test_worker_import_prefers_project_tools(self):
        from capabilities.colordeliver import install

        previous = [str(Path(install.__file__).parent), *sys.path]
        with patch.object(sys, "path", previous.copy()):
            runpy.run_path(install.__file__)
            self.assertEqual(sys.path, [str(Path(install.__file__).resolve().parents[2]), *previous])

    def test_install_checks_the_pin_uses_one_fetch_and_extracts_only_runtime_members(self):
        from capabilities.colordeliver import install

        self.assertEqual(install.SHA256, "9796b5e0e485bec1b599af4dfaf286586102891032e0ca2384547436409cd698")
        url = "https://files.pythonhosted.org/packages/a4/61/f2100d82bcc4ef7caf92e5cc8f7fc7e4a9a192b10ed9a39163c7b3654aba/"               "opencolorio-2.5.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
        stream = BytesIO()
        entries = {"PyOpenColorIO/__init__.py": b"fixture module", "PyOpenColorIO/ocio.so": b"fixture native",
                   "PyOpenColorIO.dist-info/LICENSE": b"fixture license"}
        with ZipFile(stream, "w") as archive:
            for name, payload in (entries | {"ignored.py": b"skip", "PyOpenColorIO/example.cpp": b"skip"}).items():
                archive.writestr(name, payload)
        wheel_bytes = stream.getvalue()
        checksum = sha256(wheel_bytes).hexdigest()
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            base = root / "packages" / "delivery"
            wheel = base / "ocio.whl"
            paths = []

            def download(temp, name, address, digest):
                self.assertEqual((temp.parent, name, address, digest), (base, "ocio.whl", url, checksum))
                paths.append(temp)
                file = temp / name
                file.write_bytes(wheel_bytes)
                return file

            stdout = StringIO()
            with (
                patch.object(install, "SHA256", checksum),
                patch.object(install, "runtime_path", side_effect=root.joinpath) as runtime,
                patch.object(install, "fetch", side_effect=download) as fetch,
                redirect_stdout(stdout),
            ):
                install.install()
                install.install()
                self.assertEqual(fetch.call_count, 1)
                self.assertFalse(paths[0].exists())
                self.assertEqual([call.args for call in runtime.call_args_list],
                                 [("packages/delivery",), (".",)]*2)
                self.assertEqual(wheel.read_bytes(), wheel_bytes)
                self.assertEqual({str(p.relative_to(base)): p.read_bytes() for p in base.rglob("*") if p.is_file() and p != wheel},
                                 entries)
                self.assertEqual(stdout.getvalue(), '{"ok":true,"wheel":"packages/delivery/ocio.whl"}\n'*2)
                wheel.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "^Checksum mismatch for .*ocio.whl$"):
                    install.install()
                self.assertEqual(fetch.call_count, 1)
