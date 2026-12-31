"""Report regional differences on visible skin without recolouring the head."""
import json

import cv2
import numpy as np
from PIL import Image


def check(root, out):
    folder = root/"2-layers/_work/00-dressed/labels/000"
    page, front = root/"1-sheet/view_000.png", out/"turn_000.png"
    ids, names = out/"owners/turn_000.png", out/"owners/turn_000.json"
    missing = {"status": "not measured"}
    if not all(p.is_file() for p in (folder/"face.png",page,front,ids,names)):
        return missing
    face = cv2.imread(str(folder/"face.png"),0)>127
    x,y,w,h = cv2.boundingRect(face.astype("uint8"))
    owners = json.loads(names.read_text())
    if not w*h or "skin" not in owners:
        return missing
    with Image.open(ids) as image:
        skin = np.asarray(image)==owners.index("skin")
    if skin.shape != face.shape:
        return missing
    face &= skin
    for name in ("hair","beard","eyes","mouth"):
        path = folder/(name+".png")
        if path.exists():
            face &= cv2.imread(str(path),0)<128
    v,u = np.nonzero(face)
    if not len(v):
        return missing
    dx,dy = abs((u-x)/w-.5),(v-y)/h
    regions = {
        "forehead": (dx<.27)&(dy>.11)&(dy<.28),
        "eye_sockets": (dx>.07)&(dx<.31)&(dy>=.30)&(dy<.44),
        "cheeks": (dx>.09)&(dx<.30)&(dy>=.44)&(dy<.56),
        "chin": (dx<.22)&(dy>.70)&(dy<.92),
    }
    def sample(path):
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"))[v,u]
        return cv2.cvtColor(rgb[:,None].astype("float32")/255,cv2.COLOR_RGB2LAB)[:,0]
    sheet, render = sample(page), sample(front)
    result = {}
    for name,mask in regions.items():
        if mask.sum()<20:
            result[name] = dict(missing,pixels=int(mask.sum()))
            continue
        target, seen = (np.median(values[mask],axis=0) for values in (sheet,render))
        result[name] = dict(sheet=target.tolist(),render=seen.tolist(),pixels=int(mask.sum()),
                            passes=bool(np.all(abs(target-seen)<=[4.,3.,3.])))
    return result
