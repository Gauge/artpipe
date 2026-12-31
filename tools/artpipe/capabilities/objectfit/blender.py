"""The Blender that fits the outfit. Another version changes the result, so it is refused or named."""
import json
import os
import re
import subprocess

import capacity
from paths import code_root


def pinned():
    text = json.dumps(json.loads((code_root / "setup.lock.json").read_text()))
    return re.search(r"blender-(\d+(?:\.\d+)+)-", text)[1]


def version():
    """Version of the Blender in use. Another than the pinned one needs ARTPIPE_BLENDER, set on purpose."""
    command = capacity.blender_command()
    text = subprocess.check_output([*command, "--version"], stderr=subprocess.STDOUT, timeout=60).decode(errors="replace")
    found = re.search(r"Blender (\d+(?:\.\d+)+)", text)
    if not found:
        raise ValueError(f"{command[0]} does not name its Blender version")
    if found[1] != pinned() and not os.environ.get("ARTPIPE_BLENDER", "").strip():
        raise ValueError(f"Fitting is tested with Blender {pinned()}, and {command[0]} is Blender {found[1]}. Another version "
                         "gives another result. Run ./art setup --tools --stage blender, or set ARTPIPE_BLENDER to use it on purpose.")
    return found[1]
