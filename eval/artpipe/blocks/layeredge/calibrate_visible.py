"""Make method-blind reference comparisons and fit a secondary edge gate."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_alpha import cases, suite

BACKGROUND_NAMES = ("warm wall", "painted clearing", "blue studio", "black", "white")
MEASURES = ("normal_mean", "normal_p95", "normal_peak", "bw_mean", "bw_p95", "bw_peak")


@lru_cache(maxsize=8)
def art_backgrounds(w, h, seed):
    """Three new, independent art plates with ordinary colour and contrast."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    result = []
    palettes = (
        ((226, 198, 166), (160, 113, 88), (181, 128, 98)),
        ((181, 205, 210), (93, 125, 95), (122, 148, 118)),
        ((131, 159, 188), (59, 78, 111), (90, 122, 163)),
    )
    for i, (top, bottom, details) in enumerate(palettes):
        fall = 0.18 + 0.64 * yy / max(1, h - 1)
        rgb = np.array(top) * (1 - fall[..., None]) + np.array(bottom) * fall[..., None]
        rgb += (5 * np.sin(xx / 63 + i) + 2 * np.cos((xx + yy) / 23))[..., None]
        im = Image.fromarray(np.rint(np.clip(rgb, 0, 255)).astype(np.uint8))
        d = ImageDraw.Draw(im)
        if i == 1:
            pts = [(x, int(h * (0.7 + 0.035 * np.sin(x / 68)) + 8 * rng.normal()))
                   for x in range(0, w + 50, 50)]
            d.polygon([*pts, (w,h), (0,h)], fill=details)
            for _ in range(7):
                x = int(rng.integers(0,w))
                y = int(rng.uniform(0.5,0.85)*h)
                r = max(4,int(rng.uniform(0.025,0.07)*w))
                d.ellipse((x-r,y-r,x+r,y+r),fill=(107,133,104))
        if i == 0:
            d.rectangle((0,int(h*.78),w,h), fill=details)
            d.line((0,int(h*.775),w,int(h*.775)), fill=(204,154,116), width=3)
        im = im.filter(ImageFilter.GaussianBlur(3))
        result.append(np.asarray(im))
    return result


def compose(rgb, alpha, background):
    import numpy as np
    return np.rint(np.clip(rgb * alpha[..., None] + background * (1 - alpha[..., None]),
                           0, 255)).astype(np.uint8)


def inspect_metrics(rgb, alpha, truth_rgb, truth_alpha, seed, *, images=False, normal_only=False,
                    edge_limit=None):
    import numpy as np
    from scipy import ndimage
    from layer_scoring import _de

    h, w = alpha.shape
    # Include opacity transition pixels and any predicted missing/excess support.
    a = truth_alpha >= .5
    boundary = a ^ ndimage.binary_erosion(a)
    band = (ndimage.binary_dilation(boundary, iterations=2) |
            ((truth_alpha > .02) & (truth_alpha < .98)) |
            (np.abs(alpha - truth_alpha) > .05))
    ys, xs = np.nonzero(band)
    if not len(xs):
        result = {k: 0.0 for k in MEASURES}
        if edge_limit is not None:
            result.update(edge_pixels=0, edge_over_limit_pixels=0, edge_over_limit_share=0.0)
        return result, [], (0, 0)
    # The blur needs a few pixels of context just outside the evaluation band.
    x0, x1 = max(0, xs.min()-5), min(w, xs.max()+6)
    y0, y1 = max(0, ys.min()-5), min(h, ys.max()+6)
    crop = np.s_[y0:y1, x0:x1]
    band = band[crop]
    plate_images = list(art_backgrounds(w,h,seed))
    if not normal_only:
        plate_images.extend((0., 255.))
    v, result, patches = [], {}, []
    over_limit = np.zeros(int(band.sum()), dtype=bool) if edge_limit is not None else None
    for i, bg in enumerate(plate_images):
        if not np.isscalar(bg):
            bg = bg[crop]
        src = compose(truth_rgb[crop],truth_alpha[crop],bg)
        pred = compose(rgb[crop],alpha[crop],bg)
        error = _de(src, pred).astype(np.float32)
        visual = ndimage.gaussian_filter(error, .9)
        if over_limit is not None and i < 3:
            over_limit |= np.round(visual[band], 4) > edge_limit
        v.append((float(error[band].mean()), float(np.quantile(visual[band], .95)),
                  float(visual[band].max())))
        if images:
            patches.append((src, pred, visual))
        if i in (2,4):
            prefix = "normal" if i == 2 else "bw"
            result.update({f"{prefix}_{key}": round(max(row[k] for row in v), 4)
                           for k,key in enumerate(("mean","p95","peak"))})
            v.clear()
    if over_limit is not None:
        result.update(edge_pixels=over_limit.size,
                      edge_over_limit_pixels=int(over_limit.sum()),
                      edge_over_limit_share=float(over_limit.mean()))
    if not images:
        return result, [], (0,0)
    # Choose one common detail window so the five background comparisons align.
    heat = np.maximum.reduce([p[2] for p in patches])
    pos = np.unravel_index(np.argmax(ndimage.uniform_filter(heat, size=19)), heat.shape)
    return result, [(p[0],p[1]) for p in patches], (int(pos[1]),int(pos[0]))


def predict(case, source, ref, mask, method, *, grow, model_work, models):
    import numpy as np
    from PIL import Image
    from layer_cleanup import recover_foreground
    from layer_matte import band_radius, constrain, crop_box, make_trimap, plate_alpha

    plate = np.rint(ref["behind"]).astype(np.uint8)
    if method == "truth":
        return ref["rgb"], ref["alpha"]
    if method == "true_alpha":
        a = ref["alpha"]
        b = None
    elif method == "hard":
        a = mask
        b = None
    elif method == "plate":
        radius = band_radius(*source.shape[:2])
        guide = make_trimap(mask, radius)
        x0,y0,x1,y1 = crop_box(guide,radius)
        crop = np.s_[y0:y1,x0:x1]
        a = np.zeros(mask.shape,np.float32)
        a[crop] = plate_alpha(source[crop],plate[crop],guide[crop],mask[crop])
        b = plate
    else:
        item = models[(case["set"], case["id"], ref["name"], grow)]
        stem = model_work/item["id"]
        x0,y0,x1,y1 = item["crop"]
        with Image.open(stem.with_suffix(".native.png")) as im:
            guide = np.asarray(im)
        with Image.open(stem.with_suffix(f".{method}.png")) as im:
            raw = np.asarray(im.resize((x1-x0,y1-y0),Image.Resampling.BILINEAR),np.float32)/255
        a = np.zeros(mask.shape,np.float32)
        a[y0:y1,x0:x1] = constrain(raw,guide)
        b = None
    rgba,_ = recover_foreground(source,a,plate=b)
    return rgba[...,:3], rgba[...,3]/255


def make_review(args):
    import numpy as np
    from PIL import Image, ImageDraw

    case_index = {(c["set"],c["id"]):c for c in cases(args.manifest)}
    model_work = args.prior/"model-eval"
    models={tuple(i["facts"][k] for k in ("set","case","target","grow")):i
            for i in json.loads((model_work/"crops.json").read_text())}
    candidates = []
    for line in (args.prior/"plate-release.jsonl").read_text().splitlines():
        for r in json.loads(line)["rows"]:
            if r["condition"]=="clean_plate" and r["halo_de"] is not None:
                candidates.append({**r,"method":"plate"})
    for r in json.loads((args.prior/"model-scores.json").read_text()):
        if r["halo_de"] is not None:
            candidates.append({**r,"method":r["condition"]})
    for method in ("true_alpha","hard"):
        path=args.first/("oracle.jsonl" if method=="true_alpha" else "hard.jsonl")
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r["grow"]==0 and r["halo"] is not None:
                candidates.append({**r,"halo_de":r["halo"],"method":method})
    rng=np.random.default_rng(786103)
    bins = ((.5,2),(2,4),(4,6),(6,9),(9,12),(12,15.001))
    picked, used, sets = [], set(), set()
    for role, limit in (("development",40),("confirmation",20)):
        # Lock confirmation by published holdouts and keep every background of
        # an element on one side of the review split.
        def split_rows(row):
            case=case_index.get((row["set"],row["case"]))
            if case is None:
                return False,None
            elem=case.get("props",{}).get("element_id",case["id"])
            held=case.get("holdout",case["set"] in ("layer_real","layer_artist","layeredge_faults"))
            return bool(held)==(role=="confirmation"),(row["set"],elem,row["target"])
        pool=[]
        for r in candidates:
            eligible,key=split_rows(r)
            if eligible:
                pool.append((r,key))
        rng.shuffle(pool)
        n=0
        for j in range(limit-4):
            lo,hi=bins[j%len(bins)]
            allowed=[(r,k) for r,k in pool if k not in used and lo<=r["halo_de"]<hi]
            if not allowed:
                continue
            def priority(pair):
                row,_=pair
                nm=sum(p["method"]==row["method"] for p in picked if p["split"]==role)
                ns=sum(p["set"]==row["set"] for p in picked if p["split"]==role)
                return 2*nm+ns
            row,key=min(allowed,key=priority)
            picked.append({**row,"split":role})
            used.add(key)
            n+=1
        for r,k in pool:
            if n>=limit:
                break
            if k not in used and (r["halo_de"]<=15):
                picked.append({**r,"split":role,"method":"truth"})
                used.add(k)
                n+=1
    if len(picked)!=60:
        raise RuntimeError(f"Expected 60 independent review cutouts, generated {len(picked)}")
    rng.shuffle(picked)
    args.work.mkdir(parents=True,exist_ok=True)
    sealed=[]
    overview=[]
    for i,r in enumerate(picked):
        case=case_index[(r["set"],r["case"])]
        cid=case["id"]
        truth,source,refs=suite._load({"cases":{cid:case}},cid)
        name=r["target"]
        ref={**refs[name],"name":name}
        inputs=suite.input_rows(truth,refs,r["grow"])
        mask=next(row["mask"] for row in inputs if row["name"]==name)
        rgb,alpha=predict(case,source,ref,mask,r["method"],grow=r["grow"],model_work=model_work,models=models)
        safe=ref["front"]<suite.CLEAR
        # Show only the visible portion of each key. Ignore occluding layers.
        alpha=alpha*safe
        ta=ref["alpha"]*safe
        seed=637728+i
        val,pairs,(cx,cy)=inspect_metrics(rgb,alpha,ref["rgb"],ta,seed,images=True)
        if not pairs:
            raise ValueError("Empty comparison detail")
        rid=f"{i+1:02d}"
        sealed.append({"id":rid,"seed":seed,"metrics":val,**r})
        # Use 54-pixel details at 1× and exact nearest 2×. Save whole-size
        # normal-plate views separately for reviewing missing shapes in context.
        cells=[]
        for src,pred in pairs:
            duo=[]
            for pixels in (src,pred):
                detail = Image.fromarray(pixels).crop((cx-27,cy-27,cx+27,cy+27))
                duo.append(detail)
            cells.append(duo)
        whole=Image.fromarray(compose(rgb,alpha,art_backgrounds(source.shape[1],source.shape[0],seed)[1]))
        true=Image.fromarray(compose(ref["rgb"],ta,art_backgrounds(source.shape[1],source.shape[0],seed)[1]))
        board=Image.new("RGB",(whole.width*2,whole.height))
        board.paste(true,(0,0));board.paste(whole,(whole.width,0))
        board.save(args.work/f"context-{rid}.png")
        overview.append((rid,cells))
    (args.work/"sealed.json").write_text(json.dumps(sealed,indent=1)+"\n")
    for size in (1,2):
        px=54*size
        width=43+5*(2*px+7)
        for start in range(0,len(overview),5):
            sheet=Image.new("RGB",(width,27+5*(px+6)),(42,42,42))
            draw=ImageDraw.Draw(sheet)
            draw.text((3,5),f"{size}x",fill="white")
            for j,nm in enumerate(BACKGROUND_NAMES):
                draw.text((43+j*(2*px+7),5),f"{nm}  :  ref | cut",fill="white")
            for j,(rid,cells) in enumerate(overview[start:start+5]):
                y=27+j*(px+6)
                draw.text((5,y+8),rid,fill="white")
                for k,(before,after) in enumerate(cells):
                    x=43+k*(2*px+7)
                    for x0,cell in ((x,before),(x+px+2,after)):
                        sheet.paste(cell.resize((px,px),Image.Resampling.NEAREST),(x0,y))
            sheet.save(args.work/f"review-{size}x-{start//5+1:02d}.png")
    print("60 blinded comparisons waiting for review")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,action="append",required=True)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--first",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    make_review(parser.parse_args())


if __name__=="__main__":
    main()
