"""Check how the workbench completion command handles retired hole modes."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from workbench import complete  # noqa: E402


class CompletionModes(unittest.TestCase):
    def test_retired_holopart_mode_is_refused_before_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "order.json"
            for spec in ("holopart", {"way": "holopart"}):
                path.write_text(json.dumps({"model": "missing.glb", "out": "out", "holes": {"3": spec}}))
                for action in ("propose", "fill"):
                    with self.subTest(spec=spec, action=action), redirect_stdout(StringIO()) as stdout:
                        code = complete.main([action, str(path)])
                        result = json.loads(stdout.getvalue())
                        self.assertEqual(code, 1)
                        self.assertFalse(result["ok"])
                        self.assertIn("hole 3: unsupported mode 'holopart'", result["error"])
                        self.assertFalse((path.parent / "out").exists())
