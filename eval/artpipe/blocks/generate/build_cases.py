"""Write the brief set the generate bench loads: `data/artpipe/validation/genbriefs/manifest.json` under the runtime home.

The set holds briefs (text), not images; `gbriefs.py` is the recipe, so the manifest is reproducible and has no files.
Usage: python build_cases.py [--out DIR]   (DIR defaults to the runtime home's validation root)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3] / "tools/artpipe"))

import gbriefs  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.out:
        root = Path(a.out)
    else:
        import paths
        root = paths.runtime_home / "data/artpipe/validation"
    target = root / "genbriefs" / "manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(gbriefs.manifest(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1) + "\n")
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
