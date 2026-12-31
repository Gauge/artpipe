"""Manual fallback for Linux-only setup steps. The agent guide owns the checklist."""
import re

from paths import code_root

GUIDE = "docs/artpipe/SETUP-WINDOWS.md"


def manual_steps(stages=""):
    steps = re.findall(r"^\d+\. (.+)$", (code_root / GUIDE).read_text(encoding="utf-8"), re.MULTILINE)
    detail = (f"Automatic installation for {stages} is unavailable on Windows." if stages
              else "Automatic setup for this selection needs Windows x86-64.")
    return {"ok": False, "code": "manual_setup", "type": "urn:artpipe:manual_setup",
            "title": "Manual Windows setup", "error": detail, "detail": detail,
            "guide": GUIDE, "manual_steps": steps}
