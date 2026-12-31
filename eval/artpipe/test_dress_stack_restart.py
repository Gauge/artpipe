import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from capabilities.dress_stack.restart import recover_pictures, stage_drawings


class Restart(unittest.TestCase):
    def test_previews_continue_without_repeating_a_successful_pose(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            (work/"binding.json").write_text('{"camera":{}}')
            (work/"captured.json").write_text(json.dumps({"rest":"check-000","standing":"check-001"}))
            for n in range(2):
                (work/f"check-{n:03}.npz").touch()
            seen = []

            def draw(path, camera):
                label, key = next(iter(json.loads((path/"pose-graphics.json").read_text()).items()))
                self.assertTrue((path/(key+".npz")).exists())
                seen.append(label)
                if len(seen)==2:
                    raise InterruptedError()

            with patch("capabilities.objectfit.run.render_proofs",side_effect=draw):
                with self.assertRaises(InterruptedError):
                    recover_pictures(work)
                recover_pictures(work)
                recover_pictures(work)
            self.assertEqual(seen,["rest","standing","standing"])
            self.assertFalse((work/"done").exists())

    def test_replacement_is_a_complete_set_and_preserves_registered_labels(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            layers = root/"input"
            other = root/"new"
            for directory in (layers,other):
                (directory/"outer").mkdir(parents=True)
                (directory/"_work/00-dressed/labels/180").mkdir(parents=True)
                Image.new("RGBA",(16,16)).save(directory/"outer/object_000.png")
            target = layers/"outer/object_180.png"
            Image.new("RGBA",(16,16),"white").save(target)
            with self.assertRaisesRegex(ValueError,"all views"):
                stage_drawings(other,layers,["outer"])
            Image.new("RGBA",(16,16),"red").save(other/"outer/object_180.png")
            mark = "_work/00-dressed/labels/180/outer.png"
            Image.new("L",(16,16),255).save(other/mark)
            stage_drawings(other,layers,["outer"])
            self.assertEqual(target.read_bytes(),(other/"outer/object_180.png").read_bytes())
            self.assertEqual((layers/mark).read_bytes(),(other/mark).read_bytes())
