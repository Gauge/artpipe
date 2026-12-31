"""Round 10: re-label the unaligned clean renders with the agent labels (labels_claude.json): a render the art-director pass failed is a real
defect (positive, kind = its first failed kind), a passed one stays clean. Plants keep their label. Writes a checks file for reviewer_fuse_r8.
Usage: python -I reviewer_relabel_r10.py --checks checks.json --labels labels_claude.json [--owner labels_owner.json --key label_sample_key.json] --out checks_relabelled.json
"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--checks", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True); ap.add_argument("--owner"); ap.add_argument("--key"); ap.add_argument("--adjudicated"); a = ap.parse_args()
lab = {l["id"]: l for l in json.loads(Path(a.labels).read_text())["labels"]}; blob = json.loads(Path(a.checks).read_text()); n = 0
if a.owner:   # blind reviewer answers on 24 renders: a render fails if either reviewer failed it
    ids = json.loads(Path(a.key).read_text())["ids"]
    for k, v in json.loads(Path(a.owner).read_text())["answers"].items():
        l = lab[ids[k]]
        if v["verdict"] == "fail" and l["verdict"] != "fail":
            l["verdict"] = "fail"; l["kinds"] = v["kinds"] or ["other"]
if a.adjudicated:   # final adjudication on the 24 blind items replaces both reviewers' verdicts
    for i, v in json.loads(Path(a.adjudicated).read_text())["labels"].items():
        l = lab[i]; l["verdict"] = v["verdict"]
        if v["verdict"] == "fail" and not l["kinds"]:
            l["kinds"] = ["other"]
for r in blob["rows"]:
    l = lab.get(r["id"])
    if r["set"] == "unaligned" and r["label"] == "clean" and l and l["verdict"] == "fail":
        r["label"] = "bad"; r["gate"] = l["kinds"][0] if l["kinds"] else "accents"; r["severity"] = "real"; r["real"] = True; n += 1
Path(a.out).write_text(json.dumps(blob)); print("relabelled", n, "clean renders as real defects")
