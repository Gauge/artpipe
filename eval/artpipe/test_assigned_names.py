"""The check of names that may be read before they have a value. `./art check`, which starts every suite, runs it on the code."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
import assigned


class AssignedNames(unittest.TestCase):
    def found(self, body):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tools/artpipe").mkdir(parents=True)
            (root / "art.py").write_text("def f(a, b):\n" + "".join(f"    {line}\n" for line in body.splitlines()))
            return {name for _, _, name in assigned.places(root)}

    def test_check_names_new_places_and_places_that_are_gone(self):
        with tempfile.TemporaryDirectory() as folder:
            root, reviewed = Path(folder), Path(folder) / "read.txt"
            (root / "tools/artpipe").mkdir(parents=True)
            (root / "art.py").write_text("def f(a):\n    if a:\n        x = 1\n    return x\n")
            reviewed.write_text("# read by hand\n")
            self.assertEqual(assigned.problems(root, reviewed), ["art.py f() x may have no value yet at line 4"])
            reviewed.write_text("# read by hand\nart.py f() x\n")
            self.assertEqual(assigned.problems(root, reviewed), [])
            reviewed.write_text("art.py f() x\nart.py g() y\n")
            self.assertEqual(assigned.problems(root, reviewed), ["art.py g() y is gone, take it out of read.txt"])

    def test_finds_the_faults_and_passes_what_is_safe(self):
        faults = {
            "if a:\n    x = 1\nelse:\n    b = 2\nreturn x": {"x"},                               # one branch only
            "if a:\n    import json\n    return 1\nreturn json": {"json"},                         # an import in a branch hides the module
            "for x in a:\n    pass\nreturn x": {"x"},                                             # a loop that never runs
            "try:\n    b()\n    x = 1\nexcept ValueError:\n    return x": {"x"},
            "try:\n    x = b()\nfinally:\n    print(x)": {"x"},
            "y = x\nx = 1": {"x"},
            "x = 1\ndel x\nreturn x": {"x"},
            "try:\n    b()\nexcept ValueError as e:\n    pass\nreturn e": {"e"},
        }
        safe = [
            "if a:\n    x = 1\nelse:\n    x = 2\nreturn x",
            "if a:\n    x = 1\nelse:\n    raise b\nreturn x",
            "while True:\n    x = 1\n    if a:\n        break\nreturn x",
            "return a and (x := b) and x",
            "return [x for x in a if x]",
            "try:\n    x = b()\nexcept ValueError:\n    x = 0\nreturn x",
            "with a as x:\n    return x",
        ]
        for body, names in faults.items():
            with self.subTest(body=body):
                self.assertEqual(self.found(body), names)
        for body in safe:
            with self.subTest(body=body):
                self.assertEqual(self.found(body), set())


if __name__ == "__main__":
    unittest.main()
