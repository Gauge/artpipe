"""Select pinned battery cases and hand them to the normal local Artpipe CLI."""
import argparse
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from paths import runtime_home

CATALOG = Path(__file__).with_name("battery.json")


def prompts(cases):
    """Project the prompts into corpus v1 without maintaining a second copy."""
    for row in cases:
        job = row["job"]
        for step in job["steps"]:
            text = step.get("prompt") or step.get("text")
            if text and step["kind"] != "audioqa":
                # Corpus v1 disallows underscores. MOSS is also an engine of sfx.
                kind = step["kind"]
                tags = row["tags"]
                if kind == "sfx_moss":
                    kind, tags = "sfx", [*tags, "moss"]
                name = f'{row["id"]}-{step["id"]}'.replace("_", "-")
                yield dict(id=name, type="prompt", text=text,
                           kinds=[kind], seed=step.get("seed", job["seed"]),
                           tags=tags, stratum=row["tags"][-1],
                           source="authored", license="project")


def art(*args):
    proc = subprocess.run([str(ROOT / "art"), *args], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    result = json.loads(proc.stdout)
    if proc.returncode or not result.get("ok"):
        raise RuntimeError(result)
    return result


def run(row, plan_only, fixtures):
    from regress import BATTERY_PRIORITY, prepare

    job = prepare(row, fixtures)
    plan = art("plan", json.dumps(job), "--brief", "--save", row["id"] + "-" + secrets.token_hex(4))
    if plan_only:
        return plan
    art("doctor", "--job", plan["job"])
    take = art("run", plan["job"], "--priority", str(BATTERY_PRIORITY))
    bundle = art("bundle", take["manifest"], *plan["bundle"])
    path = runtime_home / bundle["review"]
    review = json.loads(path.read_text())
    review.update(label="battery", case=row["id"], tags=row["tags"])
    for step in job["steps"]:
        # Keep reports and editing sources reviewable without staging them as game assets.
        if step["id"] not in plan["bundle"]:
            review["assets"].append(dict(id=step["id"], kind=step["kind"], files={},
                                         seed=step.get("seed", job["seed"]), reviewed=False,
                                         source=take["results"][step["id"]]))
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(review, indent=2) + "\n")
    staged.replace(path)
    return dict(manifest=take["manifest"], review=bundle["review"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--case", action="append", default=[], help="exact case ID, repeatable")
    scope.add_argument("--all", action="store_true", help="include cases outside the light sample")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true", help="save and validate jobs only")
    group.add_argument("--corpus", action="store_true", help="print a corpus v1 prompt manifest only")
    args = parser.parse_args()
    catalog = json.loads(CATALOG.read_text())
    rows = catalog["cases"]
    if unknown := set(args.case) - {r["id"] for r in rows}:
        parser.error(f"unknown cases {sorted(unknown)}")
    selected = ([r for r in rows if r["id"] in args.case] if args.case else
                [r for r in rows if args.all or r["sample"]])
    if args.corpus:
        print(json.dumps(dict(version=1, cases=list(prompts(selected))), indent=2))
        return 0
    failed = False
    for row in selected:
        try:
            print(json.dumps(dict(case=row["id"], **run(row, args.plan, catalog["fixtures"]))), flush=True)
        except (RuntimeError, ValueError, OSError) as exc:
            failed = True
            print(f'{row["id"]} failed: {exc}', file=sys.stderr)
        if not args.plan:
            time.sleep(2)  # yield the shared renderer between cases
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
