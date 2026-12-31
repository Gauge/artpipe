"""Name coherent changes of lightness in registered, like-material pixels."""
import json

import cv2
import numpy as np
from PIL import Image


def lab(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), np.float32)
    return cv2.GaussianBlur(cv2.cvtColor(rgb/255,cv2.COLOR_RGB2Lab),(7,7),1.6)


def patches(source, proof, owner, names, layers):
    # Allow six pixels of registration error in either direction at sheet scale.
    # Avoid grading the colour of a strap against the armour behind it.
    kernel = np.ones((13,13),np.uint8)
    same = np.linalg.norm((source-proof)[:,:,1:],axis=2)<8
    delta = proof[:,:,0]-source[:,:,0]
    changes = {"darker":cv2.erode(source[:,:,0],kernel)-proof[:,:,0]>15,
               "lighter":proof[:,:,0]-cv2.dilate(source[:,:,0],kernel)>15}
    groups = {}
    for i,name in enumerate(names[1:],1):
        groups.setdefault(layers.get(name,name),[]).append(i)
    rows = []
    for piece,ids in groups.items():
        mask = np.isin(owner,ids)
        seen = int(mask.sum())
        if not seen:
            continue
        x,y,w,h = cv2.boundingRect(mask.astype(np.uint8))
        roi = np.s_[y:y+h,x:x+w]
        inside = cv2.erode(mask[roi].astype(np.uint8),np.ones((9,9),np.uint8),
                           borderType=cv2.BORDER_CONSTANT,borderValue=0)
        for kind,changed in changes.items():
            active = inside & same[roi] & changed[roi]
            clean = cv2.morphologyEx(active,cv2.MORPH_OPEN,np.ones((5,5),np.uint8),
                                     borderType=cv2.BORDER_CONSTANT,borderValue=0)
            _,labels,stats,_ = cv2.connectedComponentsWithStats(clean)
            for index,(u,v,width,height,area) in enumerate(stats[1:].tolist(),1):
                if area > .01*seen:
                    rows.append(dict(piece=piece,change=kind,box_xywh=[x+u,y+v,width,height],
                                     pixels=area,seen=seen,percent=round(100*area/seen,2),
                                     median_delta_L=round(float(np.median(delta[roi][labels==index])),2)))
    return rows


def cloth_borders(source,proof,owner,names,layers,cloth):
    """Trace unregistered interior changes of lightness and blue-yellow tone."""
    rows = []
    for piece in sorted(cloth):
        ids = [i for i,name in enumerate(names) if layers.get(name,name)==piece]
        if not ids:
            continue
        mask = np.isin(owner,ids).astype(np.uint8)
        x,y,w,h = cv2.boundingRect(mask)
        if max(w,h)<=60:
            continue
        box = np.s_[y:y+h,x:x+w]
        inside = cv2.erode(mask[box],np.ones((11,11),np.uint8),
                           borderType=cv2.BORDER_CONSTANT,borderValue=0)
        for channel,label in ((0,"L"),(2,"b")):
            def edges(image):
                field = image[box][:,:,channel]
                # Compare opposite sides of the edge, beyond the blur.
                jump = np.maximum(*(abs(np.roll(field,3,axis=i)-np.roll(field,-3,axis=i)) for i in (0,1)))
                line = cv2.Canny(np.uint8(np.clip(field*2+128,0,255)) if channel==2
                                 else np.uint8(field*2),5,9)
                return (line>0)&(jump>4)
            drawn = cv2.dilate(edges(source).astype(np.uint8),np.ones((13,13),np.uint8))
            boundary = edges(proof)&(drawn==0)&(inside>0)
            closed = cv2.morphologyEx(boundary.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            contours,_ = cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            for curve in contours:
                length = cv2.arcLength(curve,True)/2
                if length<=60:
                    continue
                u,v,width,height = cv2.boundingRect(curve)
                rows.append(dict(piece=piece,channel=label,length_px=round(length,1),
                                 box_xywh=[x+u,y+v,width,height]))
    return rows


def paint_check(root,out,layers,cloth=()):
    report = {}
    for turn in range(0,360,45):
        angle = f"{turn:03d}"
        path = out/"owners"/f"turn_{angle}.png"
        try:
            with Image.open(path) as image:
                owner = np.asarray(image)
            names = json.loads(path.with_suffix(".json").read_text())
            source,proof = lab(root/"1-sheet"/f"view_{angle}.png"),lab(out/path.name)
            rows = patches(source,proof,owner,names,layers)
            borders = cloth_borders(source,proof,owner,names,layers,cloth)
            report[angle] = dict(status="warning" if rows or borders else "clear",patches=rows,borders=borders)
        except (ValueError, OSError, cv2.error) as exc:
            report[angle] = dict(status="not measured",reason=str(exc))
    return report


def grey_body(root, out, clothes):
    """Locate neutral body pixels inside sheet garment marks in rest views."""
    findings = []
    labels = root/"2-layers"/"_work"/"00-dressed"/"labels"
    for angle in (f"{a:03}" for a in range(0,360,45)):
        path = out/"owners"/f"turn_{angle}.png"
        try:
            names = json.loads(path.with_suffix(".json").read_text())
            with Image.open(path) as image:
                skin = np.asarray(image) == names.index("skin")
            with Image.open(out/path.name) as image:
                rgb = np.asarray(image.convert("RGB"))
            # Exclude white scalp highlights and near-black facial lines.
            value = rgb.mean(axis=2)
            neutral = skin & (np.ptp(rgb, axis=2) <= 12) & (value > 55) & (value < 190)
            # Several drawing labels may overlap. Count each skin pixel once.
            region = np.zeros_like(skin)
            marked = []
            for piece in clothes:
                mask = labels/angle/(piece+".png")
                if not mask.is_file():
                    continue
                with Image.open(mask) as image:
                    owned = np.asarray(image.convert("L").resize((skin.shape[1],skin.shape[0]),Image.Resampling.NEAREST)) > 127
                region |= owned
                if np.any(owned & neutral):
                    marked.append(piece)
            if not (labels/angle).is_dir():
                # Obliques lack labels. Report only a candidate over opaque,
                # distinctly darker drawing pixels, without guessing a garment.
                with Image.open(root/"1-sheet"/f"cut_{angle}.png") as image:
                    target = np.asarray(image.convert("RGBA"))
                region = (target[:,:,3] > 127) & (np.max(target[:,:,:3],axis=2) < np.min(rgb,axis=2)-15.)
            seen = neutral & region
            if seen.any():
                findings.append(dict(view=angle,marks=marked,pixels=int(seen.sum()),
                                     status="warning" if marked else "unlabelled candidate",
                                     box=list(cv2.boundingRect(seen.astype(np.uint8)))))
        except (ValueError,OSError) as exc:
            findings.append(dict(view=angle,status="not measured",reason=str(exc)))
    return findings
