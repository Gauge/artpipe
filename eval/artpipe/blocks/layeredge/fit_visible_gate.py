"""Fit and freeze the secondary edge gate from a locked method-blind review."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

NORMAL = ("normal_mean", "normal_p95", "normal_peak")
BW = ("bw_mean", "bw_p95", "bw_peak")


def counts(rows, value, limit, label):
    tp = tn = fp = fn = 0
    for row in rows:
        visible = row[label]
        detect = row["metrics"][value] > limit
        tp += visible and detect
        tn += not visible and not detect
        fp += not visible and detect
        fn += visible and not detect
    balanced = .5*(tp/max(1,tp+fn)+tn/max(1,tn+fp))
    return {"tp":tp,"tn":tn,"fp":fp,"fn":fn,"balanced_accuracy":round(balanced,4)}


def fit(dev, confirm, choices, label):
    candidates = []
    for name in choices:
        v = sorted({row["metrics"][name] for row in dev})
        limits = [max(0., v[0]-.0001), *[(a+b)/2 for a,b in zip(v,v[1:])], v[-1]]
        best = None
        for limit in limits:
            m = counts(dev,name,limit,label)
            criterion = (m["balanced_accuracy"],-m["fn"],-m["fp"])
            if best is None or criterion>best[0]:
                best = criterion,limit,m
        criterion,limit,development = best
        candidates.append({"measure":name,"limit":round(limit,5),"development":development,
                           "confirmation":counts(confirm,name,limit,label)})
    return sorted(candidates,key=lambda row:(-row["development"]["balanced_accuracy"],
                                            row["development"]["fn"],row["development"]["fp"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--gate",type=Path,required=True)
    args = parser.parse_args()
    if args.gate.exists():
        raise FileExistsError("The gate has already been frozen")
    label_file = args.work/"labels.csv"
    label_sha = hashlib.sha256(label_file.read_bytes()).hexdigest()
    assert (args.work/"label-lock.txt").read_text().split()[0]==label_sha
    labels = {r["id"]:r for r in csv.DictReader(label_file.open())}
    rows = json.loads((args.work/"sealed.json").read_text())
    assert len(rows)==len(labels)==60
    for r in rows:
        lab = labels[r["id"]]
        r["normal_visible"] = lab["normal_1x"]=="1" or lab["normal_2x"]=="1"
        r["normal_native"] = lab["normal_1x"]=="1"
        r["bw_visible"] = lab["bw_1x"]=="1" or lab["bw_2x"]=="1"
        r["defects"] = lab["defects"]
    dev = [r for r in rows if r["split"]=="development"]
    confirm = [r for r in rows if r["split"]=="confirmation"]
    normal = fit(dev,confirm,NORMAL,"normal_visible")
    native = fit(dev,confirm,NORMAL,"normal_native")
    bw = fit(dev,confirm,BW,"normal_visible")
    gate = {"name":"visible_edge","measure":normal[0]["measure"],"limit":normal[0]["limit"],"op":"<=",
            "calibration":"60 method-blind edge comparisons, any visible normal-art defect at 1x or 2x",
            "label_sha256":label_sha,"development_cases":len(dev),"confirmation_cases":len(confirm)}
    args.gate.write_text(json.dumps(gate,indent=2)+"\n")
    report = {"gate":gate,"normal_any_zoom":normal,"normal_native":native,"black_white_proxy":bw,
              "bw_wide_mean_2_proxy":{"development":counts(dev,"bw_mean",2,"normal_visible"),
                                "confirmation":counts(confirm,"bw_mean",2,"normal_visible")},
              "methods":{n:sum(r["method"]==n for r in rows) for n in {r["method"] for r in rows}},
              "development_ids":[r["id"] for r in dev],"confirmation_ids":[r["id"] for r in confirm]}
    (args.work/"calibration.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
