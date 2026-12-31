"""Re-export of tools/artpipe/refset_rotation.py for eval/artpipe/refset callers and CLI."""

from __future__ import annotations

import sys
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[3] / "tools/artpipe")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from refset_rotation import *  # noqa: F401, F403, E402
from refset_rotation import _load_rgb, main  # noqa: F401, E402

if __name__ == "__main__":
    sys.exit(main())
