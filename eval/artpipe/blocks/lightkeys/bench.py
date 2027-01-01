"""Run the existing lightsplit or layers bench on the rendered case set."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

from lightkeys.build_cases import SET, harness  # noqa: E402


def rendered_suite(block):
    original = harness.load_suite(block)
    # Both public item builders assign their existing controls, variants and thresholds
    # to light/layer_scenes. Only alias the input set during item selection.
    alias = {"lightsplit": "light_scenes", "layers": "layer_scenes"}[block]

    def items(cases, ctx):
        for case in cases:
            if case["set"] == SET:
                adapted = {**case, "set": alias}
                if block == "layers" and case["style"] == "cel_anime":
                    adapted["vars"] = {**case["vars"], "style": "cel"}
                yield from original.items([adapted], ctx)

    suite = SimpleNamespace(**vars(original))
    suite.items = items
    suite.CODE = (*original.CODE, __file__)
    return suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=("layers", "lightsplit"))
    parser.add_argument("--data", type=Path, default=harness.validation_root())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", action="append")
    parser.add_argument("-j", "--jobs", type=int, default=4)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    suite = rendered_suite(args.block)
    summary = harness.run(args.block, suite=suite, root=args.data, filters={"set": {SET}},
                          engines=set(args.engine or []), out=args.out, jobs=args.jobs, fresh=args.fresh)
    print(json.dumps({"block": args.block, "decision": summary["decision"], "overall": summary["overall"],
                      "errors": len(summary["errors"]),
                      "seconds": summary["seconds"], "output": str(args.out)}))
    return 0 if summary["decision"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
