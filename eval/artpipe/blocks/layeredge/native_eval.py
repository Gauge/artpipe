"""Evaluate native RGB or seven-channel ViTMatte on the frozen crop geometry."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import sys
import zlib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from compare_alpha import BLUR_SIGMA, RGB_SHIFT, suite
from rescore_visible import facts_of, score_target


def save_review(dest, item, facts, ref, rgba):
    """Put the answer key and evaluated cutout side by side without resampling."""
    import numpy as np
    from PIL import Image
    from calibrate_visible import art_backgrounds, compose

    h, w = rgba.shape[:2]
    seed = zlib.crc32(f"{facts['set']}:{facts['case']}:{facts['target']}".encode())
    background = art_backgrounds(w, h, seed)[1]
    expected = compose(ref["rgb"], ref["alpha"] * (1 - ref["front"]), background)
    actual = compose(rgba[..., :3], rgba[..., 3] / 255 * (1 - ref["front"]), background)
    Image.fromarray(np.concatenate((expected, actual), axis=1)).save(dest / f"{item['id']}.png")


def main():
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--label",required=True)
    parser.add_argument("--plate",choices=("clean","blurred","shifted"),default="clean")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--review-dir",type=Path)
    parser.add_argument("--review",nargs="+",default=[],help="Crop IDs to render at 1:1 with the truth on the left")
    args=parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9_-]+",args.label) is None:
        raise ValueError("Invalid result label")
    if bool(args.review) != bool(args.review_dir):
        parser.error("--review and --review-dir must be used together")
    if args.review_dir:
        args.review_dir.mkdir(parents=True,exist_ok=True)

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from scipy import ndimage
    from transformers import VitMatteForImageMatting
    from broker_runner import gpu
    from layer_cleanup import recover_foreground
    from layer_matte import constrain

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device=torch.device(args.device)
    job={"model":"vitmatte-native-eval","task":args.label,"transient":True,
         "resources":{"vram_mib":4500,"source":"native_eval_budget"}}
    lease=gpu(job,1,lambda:None,poll_interval=2) if device.type=="cuda" else nullcontext()
    seen=set()
    if args.out.exists():
        seen={json.loads(line)["item_id"] for line in args.out.read_text().splitlines()}
    previous=None
    loaded=None
    with lease, args.out.open("a") as stream, torch.inference_mode():
        model=VitMatteForImageMatting.from_pretrained(args.model,local_files_only=True,
                                                       use_safetensors=True).to(device).eval()
        conditional=model.config.backbone_config.num_channels==7
        for item in json.loads((args.work/"crops.json").read_text()):
            checked=item["id"] in seen
            review=item["id"] in args.review and not (args.review_dir/f"{item['id']}.png").exists()
            if checked and not review:
                continue
            case=item["case"]
            cid=case["id"]
            if cid!=previous:
                loaded=suite._load({"cases":{cid:case}},cid)
                previous=cid
            _,source,refs=loaded
            old=item["facts"]
            name=old["target"]
            ref=refs[name]
            x0,y0,x1,y1=item["crop"]
            crop=np.s_[y0:y1,x0:x1]
            pn=args.work/f"{item['id']}.native.png"
            with Image.open(pn) as im:
                guide=np.asarray(im)
            rgb=source[crop][...,:3].astype(np.float32)/127.5-1
            channels=[rgb,guide[...,None].astype(np.float32)/255]
            plate=None
            if conditional:
                plate=np.rint(ref["behind"]).astype(np.uint8)
                if args.plate=="blurred":
                    plate=np.rint(ndimage.gaussian_filter(plate.astype(np.float32),
                                                            (BLUR_SIGMA,BLUR_SIGMA,0))).astype(np.uint8)
                elif args.plate=="shifted":
                    plate=np.clip(plate.astype(np.int16)+RGB_SHIFT,0,255).astype(np.uint8)
                channels.append(plate[crop].astype(np.float32)/127.5-1)
            inputs=torch.from_numpy(np.concatenate(channels,axis=2)).permute(2,0,1)[None].to(device)
            h,w=guide.shape
            output=model(pixel_values=F.pad(inputs,(0,(-w)%32,0,(-h)%32))).alphas
            raw=output[0,0,:h,:w].float().cpu().numpy()
            a=np.zeros(source.shape[:2],np.float32)
            a[crop]=constrain(raw,guide)
            rgba,_=recover_foreground(source,a,plate=plate)
            facts=facts_of(case,name,old["grow"])
            if review:
                save_review(args.review_dir,item,facts,ref,rgba)
            if checked:
                continue
            rec=score_target(source,ref,{**facts,"condition":args.label,"item_id":item["id"]},
                             rgba[...,3]/255,rgba[...,:3])
            if rec is not None:
                stream.write(json.dumps(rec)+"\n")
                stream.flush()
    print(f"Scored {args.label} at native crop sizes.")


if __name__=="__main__":
    main()
