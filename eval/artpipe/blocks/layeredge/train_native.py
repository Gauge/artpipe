"""Train whole ViTMatte-S models from native-pixel, procedural exact mattes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from dataclasses import replace
from zipfile import ZIP_STORED, ZipFile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[3] / "tools/artpipe"), str(HERE.parent / "layers")]
from layer_matte import make_trimap

SEED = 7334000


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def encode_png(array):
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG", compress_level=2)
    return out.getvalue()


def prepare(args):
    import numpy as np
    import cv2

    sys.path.insert(0, str(args.soft_recipes))
    import layer_soft

    cv2.setNumThreads(1)
    specs = [s for s in layer_soft.ELEMENT_SPECS
             if s.source_kind == "procedural" and not s.holdout and "ccby" not in s.id
             and not s.builder.startswith("svg_") and not s.builder.endswith("_svg")]
    if not specs:
        raise RuntimeError("No seeded, non-holdout procedural recipes")
    fine = [s for s in specs if s.edge_type in ("hair_fur", "stems_wires", "lace_netting")]
    hair = sorted(args.blender_hair.glob("*.png")) if args.blender_hair else []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".partial.zip")
    rows = []
    with ZipFile(tmp, "w", compression=ZIP_STORED) as archive:
        for i in range(args.samples):
            seed = SEED+i
            rng = np.random.default_rng(seed)
            if hair and i%9==0:
                from PIL import Image

                rendered = hair[(i//9)%len(hair)]
                with Image.open(rendered) as im:
                    cut = np.asarray(im.convert("RGBA"))
                fg, alpha = cut[..., :3], cut[..., 3]
                recipe, style = rendered.stem, "photoreal"
            else:
                pool = fine if i%5<3 else specs
                sp = pool[int(rng.integers(len(pool)))]
                recipe, style = sp.id, sp.style
                fg, alpha = layer_soft.generate_element(replace(sp,seed=seed),
                                                        cache_3d=args.out.parent,assets_home=args.assets)
            # Paste native pixels in a small surrounding crop. No resize is applied to the cutout.
            h,w = alpha.shape
            p,q,l,r = [int(rng.integers(12,33)) for _ in range(4)]
            shape = (w+l+r,h+p+q)
            rgba = np.zeros((shape[1],shape[0],4),np.uint8)
            rgba[p:p+h,l:l+w] = np.dstack((fg, alpha))
            bg_kind = "busy" if i%4!=3 else ("plain","close")[(i//4)%2]
            bg, meta = layer_soft.make_background(bg_kind,style,fg,alpha,[l,p,w,h],shape,seed,
                                                   assets_home=args.assets)
            name = f"{i:05d}"
            archive.writestr(f"{name}.rgba.png",encode_png(rgba))
            archive.writestr(f"{name}.plate.png",encode_png(bg))
            rows.append({"id":name,"recipe":recipe,"seed":seed,"style":style,"background":meta,
                         "native_size":[w,h],"canvas":list(shape)})
            if (i+1)%40==0:
                print(f"Prepared {i+1}/{args.samples} native pairs",flush=True)
        archive.writestr("pairs.json",json.dumps({"pairs":rows},indent=1))
    os.replace(tmp,args.out)


def read_pair(archive, row, rng, conditional, plates=()):
    import cv2
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    def raster(suffix):
        with Image.open(io.BytesIO(archive.read(row["id"]+suffix))) as im:
            return np.asarray(im)
    target = raster(".rgba.png")
    if plates:
        margins = rng.integers(12,39,size=4)
        p,q,l,r = map(int,margins)
        fg = np.clip(target[...,:3].astype(np.float32) * rng.uniform(.72,1.25,3)
                     + rng.uniform(-17,17,3),0,255)
        target = np.pad(target,((p,q),(l,r),(0,0)))
        target[p:p+fg.shape[0],l:l+fg.shape[1],:3] = fg
        with Image.open(io.BytesIO(archive.read(plates[int(rng.integers(len(plates)))]))) as im:
            bg = np.asarray(im.convert("RGB"))
        h,w = target.shape[:2]
        bg = np.tile(bg, ((h+bg.shape[0]-1)//bg.shape[0], (w+bg.shape[1]-1)//bg.shape[1], 1))
        y = int(rng.integers(0,bg.shape[0]-h+1))
        x = int(rng.integers(0,bg.shape[1]-w+1))
        plate = bg[y:y+h,x:x+w]
    else:
        plate = raster(".plate.png")
    a = target[...,3]
    premult = a[...,None].astype(np.uint16)
    source = ((target[...,:3].astype(np.uint16)*premult +
               plate.astype(np.uint16)*(255-premult) + 127)//255).astype(np.uint8)
    mask = a >= int(rng.integers(52,164))
    if not mask.any():
        mask = a>2
    bias = int(rng.integers(-4,5))
    if bias>0:
        mask = ndimage.binary_dilation(mask,iterations=bias)
    elif bias<0:
        eroded = ndimage.binary_erosion(mask,iterations=-bias)
        if eroded.any():
            mask = eroded
    offset = (int(rng.integers(-4,5)),int(rng.integers(-4,5)))
    mask = ndimage.shift(mask,offset,order=0,mode="constant",cval=0,prefilter=False)
    tri = make_trimap(mask,int(rng.integers(5,15)))
    channels = [source, tri[...,None], a[...,None]]
    if conditional:
        mode = int(rng.integers(4))
        if mode==1:
            plate = cv2.GaussianBlur(plate,(0,0),float(rng.uniform(.6,2.3)))
        elif mode==2:
            plate = np.clip(plate.astype(np.int16)+rng.integers(-10,11,(1,1,3)),0,255).astype(np.uint8)
        elif mode==3:
            shift = tuple(int(x) for x in rng.integers(-1,2,2))
            plate = ndimage.shift(plate,(*shift,0),order=0,mode="nearest",prefilter=False)
        channels.append(plate)
    return np.concatenate(channels,axis=-1)


def build_model(base, conditional):
    import torch
    from transformers import VitMatteConfig, VitMatteForImageMatting

    model = VitMatteForImageMatting.from_pretrained(base,local_files_only=True,use_safetensors=True)
    if not conditional:
        return model
    config = VitMatteConfig.from_pretrained(base,local_files_only=True)
    config.backbone_config.num_channels = 7
    conditioned = VitMatteForImageMatting(config)
    weights = {}
    expanded = conditioned.state_dict()
    for key, old in model.state_dict().items():
        new = expanded[key]
        if old.shape==new.shape:
            weights[key] = old
            continue
        if old.ndim!=4 or new.shape[1]!=old.shape[1]+3 or new.shape[0]!=old.shape[0]:
            raise RuntimeError(f"Unexpected plate-input shape at {key}")
        # The finest fusion layer concatenates the raw input before its
        # upsampled context. Insert the new plate channels at that boundary.
        pos = 4
        zeros = torch.zeros_like(new[:,pos:pos+3])
        weights[key] = torch.cat((old[:,:pos],zeros,old[:,pos:]),dim=1)
    conditioned.load_state_dict(weights)
    return conditioned


def fit(args):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import VitMatteImageProcessor
    from broker_runner import gpu

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the native whole-model training experiment")
    conditional = args.variant=="plate"
    args.state.mkdir(parents=True,exist_ok=True)
    args.export.mkdir(parents=True,exist_ok=True)
    checkpoint = args.state/"resume.safetensors"
    best_path = args.state/"best.safetensors"
    identity = {"base":digest(args.base/"model.safetensors"),"pairs":digest(args.data),
                "variant":args.variant,"schedule_steps":str(args.steps),
                "development":digest(args.dev) if args.dev else ""}
    lease_job={"model":f"vitmatte-native-{args.variant}","task":f"edges-native-{args.variant}",
               "transient":True,"resources":{"vram_mib":6200,"source":"native_bf16_batch1_budget"}}

    from contextlib import nullcontext

    development_context = ZipFile(args.dev) if args.dev else nullcontext()
    with ZipFile(args.data) as dataset, development_context as dev, gpu(lease_job,1,lambda:None,poll_interval=2):
        start = time.monotonic()
        os.environ["ARTPIPE_BROKER_HELD"]="1"
        torch.cuda.reset_peak_memory_stats()
        manifest = json.loads(dataset.read("pairs.json"))
        rows, plates = manifest["pairs"], manifest.get("plates", [])
        dev_rows = json.loads(dev.read("pairs.json"))["pairs"] if dev else []
        model = build_model(args.base,conditional).cuda().train()
        named = dict(model.named_parameters())
        params = [{"params":list(model.backbone.parameters()),"lr":2e-5},
                  {"params":list(model.decoder.parameters()),"lr":8e-5}]
        optimizer = torch.optim.AdamW(params,weight_decay=.01,fused=torch.version.hip is None)
        step = 0
        best, stalled = float("inf"), 0
        if checkpoint.is_file():
            with safe_open(checkpoint,framework="pt",device="cpu") as state:
                meta = state.metadata()
                if any(meta.get(k)!=v for k,v in identity.items()):
                    raise ValueError("The checkpoint input, model variant or schedule differs")
                step = int(meta["step"])
                best, stalled = float(meta.get("dev_best", "inf")), int(meta.get("dev_stalled", "0"))
                model.load_state_dict({k.removeprefix("net."):state.get_tensor(k)
                                       for k in state.keys() if k.startswith("net.")})
                keys = set(state.keys())
                for name,param in named.items():
                    stem = f"adam.{name}."
                    optimizer.state[param] = {field:state.get_tensor(stem+field).cuda()
                                              for field in ("step","exp_avg","exp_avg_sq")
                                              if stem+field in keys}

        def save():
            values = {f"net.{k}":v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
            for name,param in named.items():
                for key,val in optimizer.state[param].items():
                    values[f"adam.{name}.{key}"] = val.detach().cpu().contiguous()
            temp = checkpoint.with_suffix(".tmp")
            save_file(values,str(temp),metadata={**identity,"step":str(step),
                                                 "dev_best":str(best),"dev_stalled":str(stalled)})
            os.replace(temp,checkpoint)

        def tensors(data):
            h,w = data.shape[:2]
            x = torch.from_numpy(data).cuda().permute(2,0,1)[None].float()
            tri = x[:,3:4]/255
            channels = [x[:,:3]/127.5-1,tri]
            if conditional:
                channels.append(x[:,5:]/127.5-1)
            return F.pad(torch.cat(channels,dim=1),(0,(-w)%32,0,(-h)%32)),tri,x[:,4:5]/255

        mixed = torch.cuda.is_bf16_supported()

        def evaluate():
            model.eval()
            errors=[]
            with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16,enabled=mixed):
                for i,row in enumerate(dev_rows):
                    data=read_pair(dev,row,np.random.default_rng(774501+i),conditional)
                    inputs,tri,truth=tensors(data)
                    h,w=truth.shape[-2:]
                    alpha=model(pixel_values=inputs).alphas[...,:h,:w].float()
                    unknown=(tri>0)&(tri<1)
                    errors.append(float(((alpha-truth).abs()*unknown).sum()/unknown.sum().clamp_min(1)))
            model.train()
            return float(np.mean(errors))

        def development_step():
            nonlocal best,stalled
            value=evaluate()
            if value < best - .0005:
                best,stalled=value,0
                temp=best_path.with_suffix(".tmp")
                save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
                          str(temp),metadata={"step":str(step),"dev_mae":str(best)})
                os.replace(temp,best_path)
            else:
                stalled+=1
            print(json.dumps({"step":step,"dev_mae":value,"best":best,"stalled":stalled}),flush=True)

        print(json.dumps({"variant":args.variant,"resume_step":step,"samples":len(rows),
                          "device":torch.cuda.get_device_name()}),flush=True)
        if dev_rows and step==0:
            development_step()
        until = min(args.steps,step+args.part_steps)
        epoch=-1
        while step<until and stalled<args.patience and time.monotonic()-start<args.seconds-70:
            rng = np.random.default_rng(SEED+step)
            new_epoch,offset = divmod(step,len(rows))
            if new_epoch!=epoch:
                epoch=new_epoch
                order=np.random.default_rng(SEED+epoch).permutation(len(rows))
            row=rows[order[offset]]
            inputs,tri,truth=tensors(read_pair(dataset,row,rng,conditional,plates))
            h,w=truth.shape[-2:]
            scale = min(1,(step+1)/300) * max(.12,.5+.5*math.cos(math.pi*step/args.steps))
            optimizer.param_groups[0]["lr"]=2e-5*scale
            optimizer.param_groups[1]["lr"]=8e-5*scale
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=mixed):
                alpha = model(pixel_values=inputs).alphas[...,:h,:w].float()
            weight = torch.where((tri>0)&(tri<1),1.,.025)
            residual = alpha-truth
            opacity = F.smooth_l1_loss(alpha,truth,reduction="none",beta=.08)
            gradients = (residual.diff(dim=-1).abs()*weight[...,1:]).sum()
            gradients += (residual.diff(dim=-2).abs()*weight[...,1:,:]).sum()
            loss = ((opacity*weight).sum()+.3*gradients)/weight.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            step+=1
            if dev_rows and step%500==0:
                development_step()
            if step%250==0:
                save()
            if step%25==0 or step==1:
                print(json.dumps({"step":step,"loss":float(loss.detach()),
                                  "seconds":round(time.monotonic()-start,2)}),flush=True)
        save()
        early_stop=stalled>=args.patience
        if step==args.steps or early_stop or args.export_partial:
            if best_path.exists() and (step==args.steps or early_stop):
                model.load_state_dict(load_file(str(best_path),device="cpu"))
            staged = args.export/f".step-{step:05d}"
            path = args.export/f"step-{step:05d}"
            if not path.exists():
                model.save_pretrained(staged,safe_serialization=True)
                proc = VitMatteImageProcessor.from_pretrained(args.base,local_files_only=True)
                proc.save_pretrained(staged)
                os.replace(staged,path)
        print(json.dumps({"variant":args.variant,"step":step,"goal":args.steps,"early_stop":early_stop,
                          "peak_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20),
                          "seconds":round(time.monotonic()-start,2)}),flush=True)


def main():
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--soft-recipes",type=Path,required=True)
    prep.add_argument("--assets",type=Path)
    prep.add_argument("--blender-hair",type=Path)
    prep.add_argument("--out",type=Path,required=True)
    prep.add_argument("--samples",type=int,default=1200)
    run = modes.add_parser("fit")
    run.add_argument("--base",type=Path,required=True)
    run.add_argument("--data",type=Path,required=True)
    run.add_argument("--variant",choices=("rgb","plate"),required=True)
    run.add_argument("--state",type=Path,required=True)
    run.add_argument("--export",type=Path,required=True)
    run.add_argument("--dev",type=Path)
    run.add_argument("--patience",type=int,default=4)
    run.add_argument("--steps",type=int,default=10000)
    run.add_argument("--part-steps",type=int,default=2500)
    run.add_argument("--seconds",type=int,choices=range(60,2581),default=2450,metavar="60..2580")
    run.add_argument("--export-partial",action="store_true")
    args = parser.parse_args()
    (prepare if args.mode=="prepare" else fit)(args)


if __name__=="__main__":
    main()
