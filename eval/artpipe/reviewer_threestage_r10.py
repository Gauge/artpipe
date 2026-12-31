"""Round 10: three-stage review against the direct comparison, on the unaligned set (output/tuning/r8/swift_unaligned_jobs2.json) with the adjudicated labels.

Stage 1 reads the reference alone into a spec of attributes, each marked determinate, ambiguous or not_visible, plus defects of the reference itself.
Stage 2 judges the render alone for intrinsic defects (hands, limbs, anatomy, artefacts), with a stylisation allowance.
Stage 3 checks only the determinate attributes of the spec against the render, colours compared allowing scene lighting (shadow and highlight shades of one hue are one colour);
ambiguous and not_visible attributes are reported as "does not apply". Direct = one call with both images (the round 8 question), run with the same endpoint and settings as control.
The endpoint comes from the ARTPIPE_VLM_* settings (key by reference, never printed). Usage:
  python -I reviewer_threestage_r10.py run --out DIR --jobs JOBS.json [--workers 4] [--side 640] [--limit N]
  python -I reviewer_threestage_r10.py score --out DIR --labels labels_claude.json --adjudicated labels_adjudicated.json
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
from reviewer_bench_r7 import request, thumb_url, parse, key_from_env, UNALIGNED  # noqa: E402

S1 = ("Read this character design image alone and write its specification. Return JSON only: "
      '{"attributes": [{"name": "hair colour", "value": "...", "status": "determinate|ambiguous|not_visible"}, {"name": "hair style", ...}, {"name": "accessories", ...}, '
      '{"name": "outfit parts and colours", ...}, {"name": "footwear", ...}, {"name": "skin and other colours (give the base hue and its shadow and highlight shades)", ...}], '
      '"reference_defects": ["defects of this image itself, if any"]}. '
      "Mark an attribute determinate only when the image shows it clearly; ambiguous when it is only suggested or cut off; not_visible when it cannot be seen.")
S2 = ("Look at this character render alone. Is there an intrinsic technical defect: extra, missing or fused fingers, missing or extra limbs, broken anatomy, "
      "smeared or garbled areas, visible artefacts? Deliberate stylisation (chibi, exaggerated proportions, flat colour) is not a defect. "
      'Reply with JSON only: {"defect": true or false, "kind": "short text"}')
S3 = ("This image is a new render of a character, possibly in another pose or crop. The specification below was read from the character's design. "
      "Check ONLY the attributes marked determinate; ignore ambiguous and not_visible ones. Compare colours allowing for scene lighting: shadow and highlight shades of the same hue are the same colour. "
      "A missing or different determinate attribute is a mismatch. Specification: {spec}\n"
      'Reply with JSON only: {{"mismatch": true or false, "attributes": ["names of mismatching determinate attributes"], "kind": "short text"}}')


def flagof(r, key):
    v = r.get(key) if isinstance(r, dict) else None
    return None if v is None else (v.strip().lower() == "true" if isinstance(v, str) else bool(v))


def run(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    url, model = os.environ["ARTPIPE_VLM_URL"], os.environ["ARTPIPE_VLM_MODEL"]; key = key_from_env(None)
    jobs = json.loads(Path(a.jobs).read_text())[: a.limit or None]
    call = lambda prompt, imgs, mt=1500: request(url, model, key, prompt, [thumb_url(p, a.side) for p in imgs], mt, 900, True)[0]
    def load(f):
        return {json.loads(l)["id"]: json.loads(l) for l in f.read_text().splitlines()} if f.is_file() else {}
    s1f = out / "stage1.jsonl"; spec = load(s1f)
    refs = sorted({j["ref"] for j in jobs if j["ref"] not in spec})
    def do1(ref):
        try:
            t = call(S1, [ref], 2500); return {"id": ref, "spec": parse(t), "raw": None if parse(t) else t[:200]}
        except Exception as e:
            return {"id": ref, "spec": None, "raw": f"{type(e).__name__}: {str(e)[:80]}"}
    with s1f.open("a") as fh, ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(do1, refs):
            fh.write(json.dumps(r) + "\n"); fh.flush(); spec[r["id"]] = r
    for stage in ("direct", "s2", "s3"):
        f = out / f"{stage}.jsonl"; done = {k for k, v in load(f).items() if not v.get("error")}
        todo = [j for j in jobs if j["id"] not in done]
        def one(j, stage=stage):
            t0 = time.time(); rec = {"id": j["id"], "label": j["label"], "gate": j["gate"], "error": None}
            try:
                if stage == "direct":
                    r = parse(call(UNALIGNED, [j["ref"], j["cand"]])); rec["flag"] = flagof(r, "defect")
                elif stage == "s2":
                    r = parse(call(S2, [j["cand"]])); rec["flag"] = flagof(r, "defect")
                else:
                    sp = spec[j["ref"]]["spec"]
                    if not sp:
                        raise ValueError("no spec")
                    det = {"attributes": [x for x in sp.get("attributes", []) if str(x.get("status", "")).lower() == "determinate"]}
                    r = parse(call(S3.format(spec=json.dumps(det)), [j["cand"]])); rec["flag"] = flagof(r, "mismatch"); rec["n_determinate"] = len(det["attributes"])
                rec["kind"] = str((r or {}).get("kind", ""))[:100] if r else None
                if rec["flag"] is None:
                    rec["error"] = "unparsed"
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {str(e)[:80]}"
            rec["secs"] = round(time.time() - t0, 1); return rec
        with f.open("a") as fh, ThreadPoolExecutor(a.workers) as ex:
            for rec in ex.map(one, todo):
                fh.write(json.dumps(rec) + "\n"); fh.flush()


def score(a):
    out = Path(a.out); lab = {l["id"]: l for l in json.loads(Path(a.labels).read_text())["labels"]}
    for i, v in json.loads(Path(a.adjudicated).read_text())["labels"].items():
        lab[i]["verdict"] = v["verdict"]
    def load(f):
        d = {}
        for l in (out / f).read_text().splitlines():
            r = json.loads(l); d[r["id"]] = r
        return d
    R = {s: load(f"{s}.jsonl") for s in ("direct", "s2", "s3")}
    ids = [i for i in R["direct"] if all(i in R[s] and not R[s][i].get("error") for s in R)]
    truth = {i: R["direct"][i]["label"] == "bad" or (i in lab and lab[i]["verdict"] == "fail") for i in ids}
    print(f"items with all stages: {len(ids)} (positives {sum(truth.values())}, clean {len(ids) - sum(truth.values())}); positives = planted plus clean renders failed by the adjudicated or agent labels")
    def row(name, f):
        pos = [i for i in ids if truth[i]]; neg = [i for i in ids if not truth[i]]
        real = [i for i in pos if R["direct"][i]["label"] == "clean"]; pl = [i for i in pos if R["direct"][i]["label"] == "bad"]
        c = lambda g: sum(f(i) for i in g) / max(1, len(g))
        print(f"{name:34s} caught {c(pos):.3f} ({sum(f(i) for i in pos)}/{len(pos)})  plants {c(pl):.3f}  real-defect renders {c(real):.3f} (n {len(real)})  false-fail {c(neg):.3f} ({sum(f(i) for i in neg)}/{len(neg)})")
    fl = lambda s: (lambda i: bool(R[s][i]["flag"]))
    row("direct (same call, nothink)", fl("direct")); row("stage 2 render alone", fl("s2")); row("stage 3 determinate comparison", fl("s3"))
    row("stage 2 OR stage 3 (three-stage)", lambda i: fl("s2")(i) or fl("s3")(i)); row("direct OR stage 2", lambda i: fl("direct")(i) or fl("s2")(i))
    for gate in sorted({R["direct"][i]["gate"] for i in ids if R["direct"][i]["label"] == "bad"}):
        g = [i for i in ids if R["direct"][i]["label"] == "bad" and R["direct"][i]["gate"] == gate]
        print(f"  plant gate {gate:14s} n {len(g):3d}  direct {sum(fl('direct')(i) for i in g)/len(g):.2f}  s2 {sum(fl('s2')(i) for i in g)/len(g):.2f}  s3 {sum(fl('s3')(i) for i in g)/len(g):.2f}")
    mk = [i for i in ids if i in lab and lab[i]["verdict"] == "fail" and R["direct"][i]["label"] == "clean"]
    print("  by label kind of real-defect renders:", {k: [sum(fl(s)(i) for i in mk if k in lab[i]["kinds"]) for s in ("direct", "s2", "s3")] + [sum(k in lab[i]["kinds"] for i in mk)] for k in sorted({k for i in mk for k in lab[i]["kinds"]})}, "(direct, s2, s3, n)")
    sp = [json.loads(l) for l in (out / "stage1.jsonl").read_text().splitlines()]
    st = [str(x.get("status")).lower() for r in sp if r["spec"] for x in r["spec"].get("attributes", [])]
    print("stage 1 spec status counts:", {k: st.count(k) for k in sorted(set(st))}, "references with a spec:", sum(bool(r["spec"]) for r in sp), "of", len(sp))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--out", required=True); r.add_argument("--jobs", required=True, help="unaligned jobs JSON, e.g. output/tuning/r8/swift_unaligned_jobs2.json under the runtime home"); r.add_argument("--workers", type=int, default=4); r.add_argument("--side", type=int, default=640); r.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score"); s.add_argument("--out", required=True); s.add_argument("--labels", required=True); s.add_argument("--adjudicated", required=True)
    a = ap.parse_args(); {"run": run, "score": score}[a.cmd](a)
