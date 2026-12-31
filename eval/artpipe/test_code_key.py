"""The key of a cached stage follows the source files that make it."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import code_key


class CodeKey(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for name, text in {
            "tool.py": "import json\nimport shared\n\ndef run():\n    import late\n    return 'pack/scene.py'\n",
            "shared.py": "def other():\n    import unrelated\n",
            "late.py": "", "unrelated.py": "", "alone.py": "",
            "pack/__init__.py": "", "pack/scene.py": "from .near import a\n", "pack/near.py": "a = 1\n",
        }.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
        for patcher in (patch.object(code_key, "ROOT", self.root),):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.forget)
        self.forget()

    def forget(self):
        code_key._uses.cache_clear()
        code_key.code_key.cache_clear()

    def key(self):
        self.forget()
        return code_key.code_key(self.root / "tool.py")

    def test_follows_imports_and_blender_scripts_but_not_work_of_shared_tools(self):
        names = [str(path.relative_to(self.root)) for path in code_key.sources(self.root / "tool.py")]
        self.assertEqual(names, ["late.py", "pack/__init__.py", "pack/near.py", "pack/scene.py", "shared.py", "tool.py"])

    def test_a_changed_helper_changes_the_key_and_another_file_does_not(self):
        first = self.key()
        (self.root / "alone.py").write_text("x = 1\n")
        self.assertEqual(self.key(), first)
        (self.root / "pack/near.py").write_text("a = 2\n")
        self.assertNotEqual(self.key(), first)


if __name__ == "__main__":
    unittest.main()
