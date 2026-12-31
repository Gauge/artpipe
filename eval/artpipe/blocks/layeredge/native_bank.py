"""Expand the native training bank with unique exact matte shapes and reusable art plates."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from train_native import encode_png


def draw(seed):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    rng=np.random.default_rng(seed)
    w,h=(int(x) for x in rng.integers(208,353,2))
    k=seed%9
    # The vector masters are generated at 2x then integrated into native pixels.
    # Pixel sprites are authored at native grid cells without antialiasing.
    scale=1 if k in (5,6,7) else 2
    w,h=w*scale,h*scale
    rgba=np.zeros((h,w,4),np.uint8)
    ink=np.array(rng.integers(26,188,3))
    accent=np.array(rng.integers(70,240,3))

    def points(seq):
        return np.rint(np.asarray(seq)).astype(np.int32)
    def colour(c,a=255):
        return tuple(int(v) for v in np.clip(c,0,255))+(int(a),)
    def polyline(seq,c,thickness=2):
        cv2.polylines(rgba,[points(seq)],False,colour(c),max(1,int(thickness)),lineType=cv2.LINE_8)

    if k in (0,1,2):
        recipe=("curved_hair","wiry_fur","fine_stems")[k]
        cx,cy=w*rng.uniform(.36,.64),h*rng.uniform(.33,.64)
        steps=np.linspace(0,1,20)
        if k==0:
            cv2.ellipse(rgba,(int(cx),int(cy)),(int(w*.17),int(h*.26)),int(rng.integers(-40,41)),
                        0,360,colour(ink),-1)
            for i in range(int(rng.integers(45,105))):
                u=rng.uniform(-1,1)
                sx,sy=cx+u*w*.16,cy-rng.uniform(.06,.23)*h
                ex,ey=cx+u*w*.29+rng.normal(0,w*.035),min(.96*h,cy+rng.uniform(.18,.61)*h)
                curve=rng.uniform(-.11,.16)*w
                x=sx+(ex-sx)*steps+curve*np.sin(np.pi*steps)
                y=sy+(ey-sy)*steps
                c=ink*.85+accent*rng.uniform(.04,.3)
                polyline(list(zip(x,y))[:13],c,rng.uniform(2.5,5.7)*scale)
                polyline(list(zip(x,y))[11:],c,rng.uniform(.7,2.3)*scale)
        elif k==1:
            rx,ry=(w*rng.uniform(.11,.22),h*rng.uniform(.19,.3))
            cv2.ellipse(rgba,(int(cx),int(cy)),(int(rx),int(ry)),0,0,360,colour(ink),-1)
            for _ in range(int(rng.integers(65,130))):
                a=rng.uniform(0,2*np.pi)
                length=rng.uniform(.93,1.72)
                curl=rng.uniform(-.18,.18)*np.sin(np.pi*steps)
                t=.8+(length-.8)*steps
                line=list(zip(cx+t*rx*np.cos(a+curl),cy+t*ry*np.sin(a+curl)))
                polyline(line,ink*.8+accent*rng.uniform(.06,.38),rng.uniform(.6,2.7)*scale)
        else:
            x0,y0=w*rng.uniform(.39,.58),h*.92
            lean=rng.uniform(-.25,.25)*w
            y=y0-.84*h*steps
            x=x0+lean*steps+w*.06*np.sin(np.pi*steps)
            polyline(list(zip(x,y)),ink,3.5*scale)
            for k2 in range(2,18):
                x0,y0=x[k2],y[k2]
                side=1 if k2%2 else -1
                sx=x0+side*w*rng.uniform(.10,.28)
                sy=y0-h*rng.uniform(.03,.16)
                ends=[(x0,y0),(x0+(sx-x0)*.55,y0+(sy-y0)*.4),(sx,sy)]
                polyline(ends,ink,1.4*scale)
                cv2.ellipse(rgba,(int(sx),int(sy)),(int(w*.016),int(h*.031)),side*65,0,360,colour(accent),-1)
    elif k in (3,4):
        recipe=("ribbons","lattice")[k-3]
        if k==3:
            for _ in range(int(rng.integers(3,12))):
                y0=rng.uniform(.13,.87)*h
                x=np.linspace(.08*w,.94*w,40)
                y=y0+w*rng.uniform(.04,.18)*np.sin(x/w*rng.uniform(5,12)+rng.uniform(-1,1))
                polyline(list(zip(x,y)),accent*rng.uniform(.5,1)+ink*.12,rng.uniform(1,5)*scale)
        else:
            for i in range(8):
                delta=h*rng.uniform(-.06,.06)
                pts=[(w*.1,h*(.14+.09*i)),(w*.48,h*(.11+.09*i)+delta),(w*.92,h*(.13+.09*i))]
                polyline(pts,ink,1.1*scale)
            for i in range(9):
                x=w*(.1+.1*i)
                polyline([(x,.14*h),(x+w*rng.uniform(-.08,.08),.47*h),(x,.9*h)],accent,1.4*scale)
    elif k in (5,6,7):
        recipe=("pixel_grid","soft_density","translucent_sheets")[k-5]
        if k==5:
            g=int(rng.integers(3,6))
            small=np.zeros((h//g,w//g,4),np.uint8)
            for i in range(int(rng.integers(3,8))):
                sh,sw=small.shape[:2]
                a=(int(rng.integers(sw//6,sw*2//3)),int(rng.integers(sh//6,sh*2//3)))
                b=(min(sw-1,a[0]+int(rng.integers(4,18))),min(sh-1,a[1]+int(rng.integers(4,18))))
                cv2.rectangle(small,a,b,colour(ink*.32),-1)
                cv2.rectangle(small,(a[0]+1,a[1]+1),(b[0]-1,b[1]-1),colour(ink if i%2 else accent),-1)
            rgba=np.repeat(np.repeat(small,g,axis=0),g,axis=1)
        else:
            yy,xx=np.mgrid[:h,:w]
            a=np.zeros((h,w),np.float32)
            for _ in range(int(rng.integers(3,7))):
                rr=((xx-rng.uniform(.23,.77)*w)/rng.uniform(.08*w,.24*w))**2
                rr+=((yy-rng.uniform(.22,.76)*h)/rng.uniform(.1*h,.27*h))**2
                if k==6:
                    v=np.maximum(0,np.exp(-rr)*rng.uniform(.32,.83)-.035)
                else:
                    rim=np.exp(-((np.sqrt(rr)-.95)/.14)**2)
                    v=np.clip((1.1-rr)*20,0,1)*(rng.uniform(.16,.38)+rim*rng.uniform(.35,.68))
                a=v+a*(1-v)
            rgb=ink+(accent-ink)*(yy/h)[...,None]
            rgba=np.dstack((np.rint(rgb).astype(np.uint8),np.rint(np.clip(a,0,1)*255).astype(np.uint8)))
    else:
        recipe="opaque_vector"
        circle=np.linspace(0,2*np.pi,int(rng.integers(4,14)),endpoint=False)
        r=rng.uniform(.62,1.,circle.shape)
        vertices=list(zip(w*(.5+.42*r*np.cos(circle)),h*(.5+.42*r*np.sin(circle))))
        cv2.fillPoly(rgba,[points(vertices)],colour(ink*.33))
        inner=[(.86*x+.07*w,.86*y+.07*h) for x,y in vertices]
        cv2.fillPoly(rgba,[points(inner)],colour(accent))
    if scale==2:
        pm=rgba.astype(np.float32)/255
        pm[...,:3]*=pm[...,3:4]
        pm=cv2.resize(pm,(w//2,h//2),interpolation=cv2.INTER_AREA)
        pm[...,:3]/=np.maximum(pm[...,3:4],1e-8)
        rgba=np.rint(np.clip(pm,0,1)*255).astype(np.uint8)
    ys,xs=np.nonzero(rgba[...,3])
    rgba=np.ascontiguousarray(rgba[ys.min():ys.max()+1,xs.min():xs.max()+1])
    return rgba,recipe,seed


def digest_shape(rgba):
    a=rgba[...,3]
    return hashlib.sha256(a.shape[0].to_bytes(4,"big")+a.shape[1].to_bytes(4,"big")+a.tobytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial",type=Path,required=True)
    parser.add_argument("--soft-recipes",type=Path,required=True)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--shapes",type=int,default=6000)
    parser.add_argument("--jobs",type=int,default=6)
    args=parser.parse_args()
    import numpy as np
    from PIL import Image

    sys.path.insert(0,str(args.soft_recipes))
    import layer_soft
    from calibrate_visible import art_backgrounds

    rows=[]
    seen=set()
    plate_names=[]
    tmp=args.out.with_suffix(".partial.zip")
    with ZipFile(tmp,"w",compression=ZIP_STORED) as z, ZipFile(args.initial) as prior:
        def add(rgba,recipe,seed):
            ys,xs=np.nonzero(rgba[...,3])
            if not len(xs):
                return
            rgba=rgba[ys.min():ys.max()+1,xs.min():xs.max()+1]
            key=digest_shape(rgba)
            if key in seen:
                return
            sid=f"{len(rows):05d}"
            z.writestr(f"{sid}.rgba.png",encode_png(rgba))
            rows.append({"id":sid,"recipe":recipe,"seed":seed,"native_size":list(rgba.shape[:2][::-1]),
                         "shape_sha256":key})
            seen.add(key)
        for row in json.loads(prior.read("pairs.json"))["pairs"]:
            with Image.open(io.BytesIO(prior.read(row["id"]+".rgba.png"))) as im:
                add(np.asarray(im),row["recipe"],row["seed"])
        print(f"Retained {len(rows)} unique softkeys and Blender shapes",flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            # Limit speculative work so the pool drains promptly at the target.
            first=7840050
            while len(rows)<args.shapes:
                for rgba,recipe,seed in pool.map(draw,range(first,first+192),chunksize=6):
                    add(rgba,recipe,seed)
                    if len(rows)>=args.shapes:
                        break
                first+=192
                print(f"{len(rows)}/{args.shapes} distinct native shapes",flush=True)

        for i in range(12):
            for j,bg in enumerate(art_backgrounds(600,600,776000+i)):
                name=f"plates/art-{i:02d}-{j}.png"
                z.writestr(name,encode_png(bg))
                plate_names.append(name)
        for style in ("photoreal","painterly","line_art"):
            for i,(rgb,source) in enumerate(layer_soft._load_real_bg_pool(style,args.assets)):
                h,w=rgb.shape[:2]
                rng=np.random.default_rng(77901+i)
                for j in range(8):
                    scale=min(h,w,850)
                    y=int(rng.integers(0,max(1,h-scale+1)))
                    x=int(rng.integers(0,max(1,w-scale+1)))
                    name=f"plates/cc0-{style}-{i}-{j}.png"
                    z.writestr(name,encode_png(rgb[y:y+scale,x:x+scale]))
                    plate_names.append(name)
        z.writestr("pairs.json",json.dumps({"pairs":rows,"plates":plate_names},indent=1))
    os.replace(tmp,args.out)
    print(json.dumps({"shapes":len(rows),"plates":len(plate_names)}),flush=True)


if __name__=="__main__":
    main()
