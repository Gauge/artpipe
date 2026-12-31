from PIL import Image


def reviews(root, out, poses_list):
    missing = []
    turns = [[root / "1-sheet" / f"view_{a:03d}.png", out / f"turn_{a:03d}.png"] for a in range(0, 360, 45)]
    poses = [[out / f"pose_{pose}_{a}.png" for a in ("000", "090")] for pose in poses_list]
    for name, pairs in (("turns", turns), ("poses", poses)):
        sheet = Image.new("RGB", (3328, 2432), "#dddddd")
        for i, pair in enumerate(pairs):
            for j, path in enumerate(pair):
                if not path.is_file():
                    missing.append(path.name)
                else:
                    with Image.open(path) as src:
                        sheet.paste(
                            src.convert("RGB").resize((416, 608), Image.Resampling.LANCZOS),
                            ((2 * (i % 4) + j) * 416, i // 4 * 608),
                        )
        sheet.save(out / f"{name}.jpg", quality=92)
    head_comparison(root, out)
    if not (out/"head.png").exists():
        missing.append("head.png")
    return missing


def outline_overlap(root, out):
    """Compare registered silhouettes without rescaling or shifting the figure."""
    import numpy as np

    scores = {}
    for turn in range(0, 360, 45):
        angle = f"{turn:03d}"
        cut = root / "1-sheet" / f"cut_{angle}.png"
        image = out / f"turn_{angle}.png"
        if not cut.is_file() or not image.is_file():
            continue
        with Image.open(cut) as src:
            expected = np.asarray(src.convert("RGBA"))[:, :, 3] > 127
        owner = out / "owners" / image.name
        with Image.open(owner if owner.exists() else image) as src:
            if owner.exists():
                actual = np.asarray(src) > 0
            else:
                # Historical RGB proofs use a single solid background.
                rgb = np.asarray(src.convert("RGB"))
                actual = np.any(rgb != rgb[0, 0], axis=2)
        if actual.shape == expected.shape:
            scores[angle] = round(int((expected & actual).sum()) / max(1, int((expected | actual).sum())), 5)
    return scores


def head_comparison(root, out):
    """Keep sheet scale and registration for all three views."""
    mark = root / "2-layers/_work/00-dressed/labels/000/face.png"
    if not mark.exists():
        return
    with Image.open(mark) as source:
        box = source.getbbox()
    if not box:
        return
    x,y,u,v = box
    side = 2*max(u-x,v-y)
    top = max(0, y-side//4)
    sheet = Image.new("RGB",(side*3,side*2))
    for i, angle in enumerate(("000","045","090")):
        for j, file in enumerate((root/"1-sheet"/f"view_{angle}.png",out/f"turn_{angle}.png")):
            if not file.exists():
                return
            with Image.open(file) as src:
                left = (src.width-side)//2
                sheet.paste(src.crop((left,top,left+side,top+side)),(i*side,j*side))
    sheet.resize((sheet.width*3,sheet.height*3),Image.Resampling.LANCZOS).save(out/"head.png")


def regional_overlap(root, out, limit=.70):
    """Register once per drawing. Never optimise a shift separately for each part."""
    import cv2
    import numpy as np

    def iou(a, b):
        return int((a & b).sum()) / max(1, int((a | b).sum()))

    def compare(a, b):
        h,w = a.shape
        x,y = round(w*.018)*4,round(h*.0066)
        window = np.pad(a.astype(np.float32), ((y,y),(x,x)))
        matches = cv2.matchTemplate(window, b.astype(np.float32), cv2.TM_CCORR)
        sample = matches[::max(y,1),::4]
        dy,dx = np.unravel_index(sample.argmax(),sample.shape)
        dy *= max(y,1)
        dx *= 4
        dx,dy = int(dx)-x,int(dy)-y
        shifted = np.pad(b,((y,y),(x,x)))[y-dy:y-dy+h,x-dx:x-dx+w]
        return shifted,[dx,dy]

    result, legs = {}, {}
    for turn in range(0,360,45):
        angle = f"{turn:03d}"
        cut = root/"1-sheet"/f"cut_{angle}.png"
        owner = out/f"turn_{angle}.png"
        if not cut.exists() or not owner.exists():
            result[angle] = dict(status="not measured", reason="Missing drawing or owner image")
            continue
        with Image.open(cut) as src, Image.open(owner) as actual:
            a = np.asarray(src.convert("RGBA"))[...,3]>127
            rgb = np.asarray(actual.convert("RGB"), dtype=np.int16)
            bg = np.median(np.concatenate([rgb[:,:10],rgb[:,-10:]],axis=1),axis=(0,1))
            b = np.abs(rgb-bg).max(axis=2)>14
        if a.shape!=b.shape or not a.any() or not b.any():
            result[angle] = dict(status="not measured", reason="Empty or incompatible silhouettes")
            continue
        _,shift = compare(a,b)
        b = np.roll(b,shift[0],axis=1)
        rows = np.flatnonzero(a.any(axis=1))
        top,bottom = rows[0],rows[-1]+1
        # Proportional bands from the crown to the soles, shared by both images.
        cuts = np.rint(top+(bottom-top)*np.array([0,.14,.53,.75,1])).astype(int)
        regions = {}
        for name,y,z in zip(("head","torso","thigh","below"), cuts, cuts[1:]):
            score = iou(a[y:z],b[y:z])
            regions[name] = dict(iou=round(score,5), limit=limit, passes=score>=limit,
                                 status="pass" if score>=limit else "warning")
        result[angle] = dict(horizontal_shift_px=shift[0], regions=regions, rows=cuts.tolist())
        legs[angle] = a[cuts[-2]:cuts[-1]]
    # A low score alone is insufficient. Require conflicting opposite profiles
    # and agreement with the front and with the torso in both profiles.
    if {"000","090","270"} <= legs.keys():
        a = legs["090"]
        b = cv2.resize(legs["270"][:,::-1].astype(np.uint8),a.shape[::-1],interpolation=cv2.INTER_NEAREST)>0
        if iou(a,compare(a,b)[0]) < .50 and result["000"]["regions"]["below"]["iou"] >= limit:
            for view,other in (("090","270"),("270","090")):
                row = result[view]["regions"]["below"]
                if (row["iou"] < .40 and result[other]["regions"]["below"]["iou"] >= .60
                        and min(result[k]["regions"]["torso"]["iou"] for k in (view,other))>=limit):
                    row.update(status="excluded", passes=None, reason="drawing contradicts the front")
    return result
