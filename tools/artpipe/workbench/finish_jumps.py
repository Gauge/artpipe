"""Find straight material-colour jumps that the registered photographs do not show."""
from itertools import chain

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from capabilities.retexture import mesh, raster


def atlas_probes(surface,size):
    """Inspect a jump in the atlas as well as on the visible curved surface."""
    by_atlas = {}
    for material in np.unique(surface.material):
        image = surface.rows[material]["maps"].get("base_color")
        if image is not None:
            by_atlas.setdefault(id(image),(image,[]))[1].append(material)
    width = max(256,min(size,1024))
    for i,(image,materials) in enumerate(by_atlas.values()):
        select = np.flatnonzero(np.isin(surface.material,materials))
        face,weight,_ = raster.fill(surface.uv[select]*width,(width,width))
        y,x = np.nonzero(face >= 0)
        if len(y) < 100:
            continue
        ids = select[face[y,x]]
        bary = weight[y,x]
        rgb = surface.samples(ids,bary)[0]
        lab = cv2.cvtColor(rgb.astype(np.float32).reshape(-1,1,3),cv2.COLOR_RGB2Lab).reshape(-1,3)
        points = (surface.position[ids]*bary[...,None]).sum(1)
        index = np.full(face.shape,-1,np.int32)
        index[y,x] = np.arange(len(y))
        yield {"name":f"base colour atlas {i+1}","atlas":True,"base":lab,"points":points,
               "base_rgb":rgb,"geometry_normal":surface.mesh_normals(ids,bary),
               "material":surface.material[ids],"index":index,"x":x,"y":y,
               "source_scale": image.shape[1]/width,
               "reach": .045*float(np.ptp(points,axis=0).max())}


def _lookup(view, pixels):
    h,w = view["index"].shape
    x,y = np.rint(pixels).astype(np.int32).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x,y = np.clip(x,0,w-1),np.clip(y,0,h-1)
    return np.where(inside,view["index"][y,x],-1),y,x


def lines(view):
    """Return spatial hypotheses from unlit colour, or None if the interior cannot be scanned."""
    index = view["index"]
    size = max(index.shape)
    interior = ndimage.binary_erosion(index >= 0,iterations=3)
    if interior.sum() < 100:
        return None
    base = np.zeros((*index.shape,3),np.float32)
    base[view["y"],view["x"]] = view["base"]
    fields = np.clip(base*np.array([2.55,1.6,1.6])+[0,128,128],0,255).astype(np.uint8)
    edges = np.bitwise_or.reduce([cv2.Canny(np.ascontiguousarray(field),7,16)
                                  for field in np.moveaxis(fields,-1,0)])
    minimum = max(18,round(.026*size))
    segments = []
    signals = [edges]
    tones = [np.ascontiguousarray(fields[...,0])]
    if "target" in view:
        observed = np.zeros(index.shape,np.float32)
        observed[view["y"],view["x"]] = view["target"][:,0]
        residual = np.clip(128 + 3*(base[...,0]-observed),0,255).astype(np.uint8)
        signals.append(cv2.Canny(residual,8,19))
        tones.append(residual)
    detector = cv2.createLineSegmentDetector()
    for tone in tones:
        found = detector.detect(tone)[0]
        if found is not None:
            plausible = [t for t in found.reshape(-1,4) if np.linalg.norm(t[:2]-t[2:]) >= minimum]
            segments.extend(sorted(plausible,key=lambda t:-np.linalg.norm(t[:2]-t[2:]))[:180])
    for field in signals:
        field[~interior] = 0
        found = cv2.HoughLinesP(field,1,np.pi/180,max(10,minimum//2),minLineLength=minimum,maxLineGap=5)
        if found is not None:
            segments.extend(sorted(found.reshape(-1,4),key=lambda t:-np.linalg.norm(t[:2]-t[2:]))[:140])
    result = []
    for segment in segments:
        start,end = segment.reshape(2,2).astype(np.float32)
        span = end-start
        length = float(np.linalg.norm(span))
        across = np.array([-span[1],span[0]],np.float32)/length
        middle = .5*(start+end)
        if any(np.linalg.norm(middle-old["middle"]) < max(9.,.17*length) and
               abs(np.dot(across,old["across"]))>.9 for old in result):
            continue
        centre = start+np.linspace(.07,.93,29,dtype=np.float32)[:,None]*span
        offset = across*np.clip(size*.005,2.5,5.)
        a,_,_ = _lookup(view,centre-offset)
        b,_,_ = _lookup(view,centre+offset)
        valid = (a>=0) & (b>=0)
        a,b = a[valid],b[valid]
        same = view["material"][a] == view["material"][b]
        # A line across an occlusion or between pieces can have a real jump.
        point_a,point_b = view["points"][a],view["points"][b]
        if view.get("atlas"):
            continuous = np.linalg.norm(point_b-point_a,axis=1) < view["reach"]
        else:
            depth = np.abs((point_b-point_a)@view["cam"].back)
            continuous = depth*view["cam"].scale < 22.
        valid = same & continuous
        if valid.sum() < 16:
            continue
        a,b = a[valid],b[valid]
        difference = view["base"][b]-view["base"][a]
        median = np.median(difference,axis=0)
        contrast = float(np.linalg.norm(median))
        if contrast < 4.5:
            continue
        direction = median/contrast
        supported = difference@direction >= max(3.5,.50*contrast)
        if supported.mean() < .66:
            continue
        a,b = a[supported],b[supported]
        material = int(np.median(view["material"][a]))
        if np.mean(view["material"][a] == material) < .9:
            continue
        outer_a,_,_ = _lookup(view,centre-2*offset)
        outer_b,_,_ = _lookup(view,centre+2*offset)
        have = (outer_a>=0) & (outer_b>=0)
        if have.sum() < 12:
            continue
        far = (view["base"][outer_b[have]]-view["base"][outer_a[have]])@direction
        edge = contrast-.5*float(np.median(far))
        if edge < 1.6:
            continue
        normals = view.get("geometry_normal")
        pixel_rgb = view.get("base_rgb")
        result.append({"start":start,"end":end,"middle":middle,"across":across,"edge":edge,
                       "direction":direction,"contrast":contrast,"material":material,
                       "left":view["points"][a],"right":view["points"][b],
                       "edge_normal":mesh.unit(normals[a]+normals[b]) if normals is not None else np.zeros((len(a),3)),
                       "left_rgb":pixel_rgb[a] if pixel_rgb is not None else np.ones((len(a),3)),
                       "right_rgb":pixel_rgb[b] if pixel_rgb is not None else np.ones((len(b),3))})
        if len(result) == 40:
            break
    return result


def witness(view, candidate):
    """Measure the same two strips only where this camera sees both in the reference."""
    camera = view["cam"]
    points = np.concatenate((candidate["left"],candidate["right"]))
    pixels,depth = camera.project(points)
    left,right = np.split(pixels,2)
    separation = np.linalg.norm(left-right,axis=1)
    step = .5*(candidate["right"]-candidate["left"])
    outside,_ = camera.project(np.concatenate((candidate["left"]-step,candidate["right"]+step)))
    across = (right-left)/np.maximum(separation[:,None],.01)
    normal = np.tile(across,(2,1))
    tolerance = min(3.,max(1.,2.2/view["source_scale"]))
    lit = view.get("lit")
    if lit is not None:
        model_a,model_b = np.split(_lookup(view,pixels)[0],2)
        bound_a,bound_b = np.split(_lookup(view,outside)[0],2)
        opaque = view["rendered"]
        interior = (model_a>=0) & (model_b>=0) & opaque[model_a] & opaque[model_b]
        has_bounds = (bound_a>=0) & (bound_b>=0) & opaque[bound_a] & opaque[bound_b]
        expected = (lit[model_b]-lit[model_a])@candidate["direction"]
        model_sharp = expected.copy()
        model_sharp[has_bounds] -= .5*((lit[bound_b[has_bounds]]-lit[bound_a[has_bounds]])
                                      @ candidate["direction"])
        # The known light can hide an atlas discontinuity in a shadow or
        # specular peak. Such a picture cannot witness its absence.
        can_judge = interior & (expected > 2.8) & (model_sharp > 1.15)
        colour_floor = np.maximum(2.8,.45*expected)
        sharp_floor = np.maximum(1.15,.5*model_sharp)
    else:
        can_judge = np.ones(separation.shape,bool)
        colour_floor = np.full(separation.shape,max(2.8,.45*candidate["contrast"]))
        sharp_floor = np.full(separation.shape,max(1.15,.5*candidate["edge"]))
    best = None
    # Small outline/crop misregistration can move a real edge in one witness.
    # Require one coherent displacement over the whole strip, rather than
    # selecting its most similar colour independently at each point.
    for shift in (0.,-tolerance,tolerance):
        indices,y,x = _lookup(view,pixels+shift*normal)
        visible = ((indices >= 0) & (view["material"][indices] == candidate["material"])
                   & (np.abs(view["depth"][y,x]-depth)*camera.scale < 3.4+abs(shift)))
        a,b = np.split(indices,2)
        shows_a,shows_b = np.split(visible,2)
        seen = shows_a & shows_b & can_judge & (separation >= 2.2)
        if seen.sum() < max(8,len(a)*.36):
            continue
        a,b = a[seen],b[seen]
        contrast = (view["target"][b]-view["target"][a])@candidate["direction"]
        index,_,_ = _lookup(view,outside+shift*normal)
        outer_a,outer_b = (v[seen] for v in np.split(index,2))
        has_outer = (outer_a>=0) & (outer_b>=0)
        sharp = contrast.copy()
        sharp[has_outer] -= .5*((view["target"][outer_b[has_outer]]-view["target"][outer_a[has_outer]])
                               @ candidate["direction"])
        matches = float(np.mean((contrast >= colour_floor[seen]) & (sharp >= sharp_floor[seen])))
        row = {"view":view["name"],"support":int(len(a)),"matching_share":round(matches,3),
               "signed_lab_jump":round(float(np.median(contrast)),2)}
        if best is None or row["matching_share"] > best["matching_share"]:
            best = row
    return best


def _find_pairs(views, extra):
    """Report a jump only when at least two camera directions corroborate its absence."""
    issues = []
    attempted = 0
    unchecked = 0
    scanned = 0
    for view in chain(views,extra):
        candidates = lines(view)
        if candidates is None:
            continue
        scanned += 1
        for candidate in candidates:
            attempted += 1
            evidence = []
            directions = []
            for other in views:
                match = witness(other,candidate)
                if match is None:
                    continue
                if match["matching_share"] >= .58:
                    break
                if not any(float(other["cam"].back@d) > .985 for d in directions):
                    directions.append(other["cam"].back)
                evidence.append(match)
            else:
                if len(directions) < 2:
                    unchecked += 1
                    continue
                coordinates = np.vstack((candidate["start"],candidate["end"])) * view["source_scale"]
                issue = {"what":"straight colour jump unsupported by the reference views",
                         "view":view["name"],"line_px":np.rint(coordinates).astype(int).tolist(),
                         "colour_jump_lab":round(candidate["contrast"],2),"material":candidate["material"],
                         "witnesses":evidence}
                issues.append((issue,candidate))
    issues.sort(key=lambda i:-i[0]["colour_jump_lab"])
    # Keep localized examples, retaining distinct affected views.
    limited = []
    for item,candidate in issues:
        if sum(p["view"]==item["view"] and p["material"]==item["material"] for p,c in limited) < 3:
            limited.append((item,candidate))
    return limited,attempted,unchecked,scanned


def find(views,extra=()):
    if not views or not any(float(view["cam"].back@views[0]["cam"].back) <= .985 for view in views[1:]):
        return {"status":"not checked","surfaces_scanned":0,"lines_examined":0,"issues":[]}
    pairs,attempted,unchecked,scanned = _find_pairs(views,extra)
    return {"status":"fail" if pairs else ("not checked" if unchecked or not scanned else "pass"),
            "surfaces_scanned":scanned,
            "lines_examined":attempted,"unsupported_lines_unchecked":unchecked,
            "issues":[issue for issue,_ in pairs]}


def repair(views, extra, positions, normals, materials, colour):
    """Feather only the colour axis of jumps confirmed at corresponding 3D strips."""
    pairs,attempted,unchecked,scanned = _find_pairs(views,extra)
    result = colour.copy()
    repaired = 0
    for material in {candidate["material"] for _,candidate in pairs}:
        candidates = [candidate for _,candidate in pairs if candidate["material"] == material]
        left = np.concatenate([c["left"] for c in candidates])
        right = np.concatenate([c["right"] for c in candidates])
        mid = .5*(left+right)
        edge_normals = np.concatenate([c["edge_normal"] for c in candidates])
        radius = np.clip(1.15*np.linalg.norm(left-right,axis=1),.35,8.)
        first = np.log(np.maximum(mesh.to_linear(np.concatenate([c["left_rgb"] for c in candidates])),.012))
        last = np.log(np.maximum(mesh.to_linear(np.concatenate([c["right_rgb"] for c in candidates])),.012))
        level = .5*(first+last)
        delta = last-first
        axis = mesh.unit(delta)
        limit = .60*np.linalg.norm(delta,axis=1)
        index = np.flatnonzero(materials == material)
        # Use position plus surface normal, so the nearby other wall of a
        # cavity cannot borrow these corrections through the material.
        tree = cKDTree(np.column_stack((mid,edge_normals*8.)))
        distance,closest = tree.query(np.column_stack((positions[index],normals[index]*8.)),
                                      distance_upper_bound=8.,workers=2)
        covered = np.isfinite(distance)
        index,closest,distance = index[covered],closest[covered],distance[covered]
        fade = np.clip(1. - distance/radius[closest],0.,1.)
        fade = fade*fade*(3.-2.*fade)
        active = fade > 0
        index,closest,fade = index[active],closest[active],fade[active]
        if not len(index):
            continue
        log = np.log(np.maximum(result[index],.012))
        excess = ((log-level[closest])*axis[closest]).sum(1)
        excess = np.clip(excess,-limit[closest],limit[closest])
        result[index] = np.exp(log-.94*fade[:,None]*excess[:,None]*axis[closest])
        repaired += len(index)
    return result, {"surfaces_scanned":scanned,"lines_examined":attempted,"unsupported_lines_unchecked":unchecked,
                    "issues":[issue for issue,_ in pairs],"changed_texels":repaired}
