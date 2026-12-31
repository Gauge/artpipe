"""Score both frozen edge gates on the same targets and background seeds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from compare_alpha import cases, suite


CONDITIONS = ("hard", "trimap_cpu", "plate_cpu", "exact_alpha")


def score_target(source, ref, facts, alpha, rgb):
    name = facts["target"]
    seed = zlib.crc32(f"{facts['set']}:{facts['case']}:{name}".encode())
    scored = suite.score(source,{name:ref},{name:alpha},{name:rgb},visible_seed=seed)
    m = scored["per_target"][name]
    if m["halo_de"] is None:
        return None
    return {**facts,**m,"legacy_pass":m["halo_de"]<=suite.LIMITS["halo_de"][1] and
            m["boundary_f"]>=suite.LIMITS["boundary_f_min"][1],
            "visible_pass":m["visible_edge"]<=suite.VISIBLE_GATE["limit"]}


def facts_of(case,name,grow):
    t = case.get("vars",{})
    return {"case":case["id"],"target":name,"grow":grow,"set":case["set"],"style":case["style"],
            "edge":t.get("edge_type",t.get("edge")),
            "element":case.get("props",{}).get("element_id",f"{case['id']}/{name}"),
            "holdout":case.get("holdout",case["set"] in ("layer_real","layer_artist","layeredge_faults"))}


def score_case(entry):
    import numpy as np
    from layer_matte import band_radius, crop_box, make_trimap, cpu_alpha, plate_alpha
    from layer_cleanup import recover_foreground

    case, grows, conditions = entry
    cid = case["id"]
    truth,source,refs=suite._load({"cases":{cid:case}},cid)
    rows=[]
    radius=band_radius(*source.shape[:2])
    for grow in grows:
        for row in suite.input_rows(truth,refs,grow):
            name=row["name"]
            ref=refs[name]
            mask=row["mask"]
            if (ref["visible"]>0).sum()<24:
                continue
            guide=make_trimap(mask,radius)
            x0,y0,x1,y1=crop_box(guide,radius)
            crop=np.s_[y0:y1,x0:x1]
            plate=np.rint(ref["behind"]).astype(np.uint8)
            facts = facts_of(case,name,grow)
            for condition in conditions:
                b=None
                if condition=="hard":
                    a=mask
                elif condition=="exact_alpha":
                    a=ref["alpha"]
                else:
                    a=np.zeros(mask.shape,np.float32)
                    view=source[crop]
                    g=guide[crop]
                    m=mask[crop]
                    if condition=="plate_cpu":
                        b=plate
                        sub=plate_alpha(view,b[crop],g,m)
                    else:
                        sub=cpu_alpha(view,g,m)
                    a[crop]=sub
                rgba,_=recover_foreground(source,a,plate=b)
                rec=score_target(source,ref,{**facts,"condition":condition},rgba[...,3]/255,rgba[...,:3])
                if rec is not None:
                    rows.append(rec)
    return {"set":case["set"],"case":cid,"rows":rows}


def score_models(work,labels):
    import numpy as np
    from PIL import Image
    from layer_cleanup import recover_foreground
    from layer_matte import constrain

    previous=None
    loaded=None
    for item in json.loads((work/"crops.json").read_text()):
        case=item["case"]
        cid=case["id"]
        if previous!=cid:
            loaded=suite._load({"cases":{cid:case}},cid)
            previous=cid
        _,source,refs=loaded
        old=item["facts"]
        name=old["target"]
        ref=refs[name]
        stem=work/item["id"]
        with Image.open(stem.with_suffix(".native.png")) as im:
            guide=np.asarray(im)
        x0,y0,x1,y1=item["crop"]
        for label in labels:
            with Image.open(stem.with_suffix(f".{label}.png")) as im:
                raw=np.asarray(im.resize((x1-x0,y1-y0),Image.Resampling.BILINEAR),np.float32)/255
            alpha=np.zeros(source.shape[:2],np.float32)
            alpha[y0:y1,x0:x1]=constrain(raw,guide)
            rgba,_=recover_foreground(source,alpha)
            rec=score_target(source,ref,{**facts_of(case,name,old["grow"]),"condition":label},
                             rgba[...,3]/255,rgba[...,:3])
            if rec is not None:
                yield rec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--manifest",action="append",type=Path,default=[])
    parser.add_argument("--grow",type=int,choices=(0,2),nargs="+",default=[0,2])
    parser.add_argument("--conditions",choices=CONDITIONS,nargs="+",default=CONDITIONS)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--model-work",type=Path)
    parser.add_argument("--labels",nargs="+",default=["stock","tuned"])
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.model_work:
        args.out.write_text(json.dumps(list(score_models(args.model_work,args.labels)),indent=1)+"\n")
        return
    done=set()
    if args.out.exists():
        for l in args.out.read_text().splitlines():
            old=json.loads(l)
            done.add((old["set"],old["case"]))
    pending = [(c,args.grow,args.conditions) for c in cases(args.manifest) if (c["set"],c["id"]) not in done]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool,args.out.open("a") as stream:
        for doc in pool.map(score_case,pending):
            stream.write(json.dumps(doc)+"\n")
            stream.flush()
            print(doc["case"],flush=True)


if __name__=="__main__":
    main()
