"""Open bands from registered marks and sewn endpoints."""
import json
import re
import numpy as np
from PIL import Image
from scipy import ndimage as nd

import glbcheck
from band_station import transfer
from band_build import export, seated_path
from band_bind import cloth_weights
from band_edges import runs
from band_surface import geometry


def traces(mask):
    """Follow both shoulders down to the first continuous waist tie."""
    rows = []
    for y, row in enumerate(mask):
        spans = [(left, r) for left, r in runs(row) if r-left >= 3]
        if len(spans) == 2:
            rows.append((y, *np.mean(spans, axis=1), *np.diff(spans).ravel()))
        elif rows and len(spans) == 1 and spans[0][1]-spans[0][0] > .7*(rows[0][2]-rows[0][1]):
            break
    if len(rows) < 12:
        raise ValueError("Rear straps need two visible branches above the waist")
    y, left, r, a, b = np.asarray(rows).T
    split = np.argmax(np.diff(y))
    if split < 3 or split > len(y)-5:
        raise ValueError("Cannot locate the rear crossing")
    height = np.arange(y.min()+2, y.max()+1)
    paths = []
    for front, back in ((left,r),(r,left)):
        x = np.where(y <= y[split], front, back)
        u = nd.gaussian_filter1d(np.interp(height,y,x), 4)
        paths.append(np.column_stack((u,height)))
    width = np.median(np.r_[a,b])/np.hypot(1,np.median(np.abs(np.gradient(paths[0][:,0]))))
    return paths, width


def join_end(mesh, end, target, width):
    """Seat the end cross section on the matching edge, easing over two widths."""
    rows = mesh.vertices.reshape(-1,28,3)[::end]
    centre = rows[:,[6,7,20,21]].mean(1)
    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(centre,axis=0),axis=1))]
    mix = np.clip(1-distance/(2*width),0,1)
    rows += (target-centre[0]) * (mix*mix*(3-2*mix))[:,None,None]


def shoulder_return(path, target, support, width):
    """Compatibility for an already seated path. New paths supply both ends."""
    point = target.vertices[np.argmin(np.linalg.norm(target.vertices-path[0],axis=1))]
    if np.linalg.norm(point-path[0])>.4*width:
        raise ValueError("Supply the attachment marks for both ends and rerun band routing.")
    return path,point


def settle_tie(mesh, target_mesh, width):
    """Continue both waist ends into the nearest edge at the same height."""
    for end in (1, -1):
        center = mesh.vertices.reshape(-1, 28, 3)[::end][0].mean(0)
        diff = target_mesh.vertices - center
        target = target_mesh.vertices[np.argmin(np.linalg.norm(diff * [1, 3, 1], axis=1))]
        if np.linalg.norm(target - center) > width * 3:
            raise ValueError("Edge is more than three widths away. Supply the end marks and rerun.")
        join_end(mesh, end, target, width)


def build(root, row, supports, folder, *, preview=False):
    """Bind each marked course to its measured support, preserving both seams."""
    from band_measure import FREE_ENDS
    from band_tension import audit, finish_contact, seat, taut,stretch,gauges,frame_hit,buckle,underpass
    from band_surface import unit
    from band_route import Surface, anchor, route, solid, ring

    key = row["id"]
    camera = json.loads((root/"4-model/camera.json").read_text())
    rig = root/"5-rig/rig.glb"
    labels = root/"2-layers/_work/00-dressed/labels"
    images, masks = {}, {}
    source_key = row.get("label_source",key)
    if not re.fullmatch("[a-z0-9_-]{1,48}",source_key):
        raise ValueError(f"{key}: supply a registered layer ID for the colour source and rerun.")
    for view in camera["views"]:
        angle = f"{int(view):03d}"
        source = root/"1-sheet"/f"view_{angle}.png"
        label = labels/angle/(source_key+".png")
        if not label.is_file():
            label = root/"2-layers"/key/f"mask_{angle}.png"
        if source.is_file() and label.is_file():
            with Image.open(label) as image:
                mask = np.asarray(image.convert("L"))>127
            if mask.any():
                with Image.open(source) as image:
                    images[angle] = np.asarray(image.convert("RGB"))
                masks[angle] = mask
    if not masks:
        raise ValueError(f"{key}: supply a registered band label and matching sheet view, then rerun.")
    swatch = np.concatenate([images[a][m] for a,m in masks.items()])
    donor = np.median(swatch,axis=0).astype("uint8").reshape(1,1,3)
    parts, paths, meshes, surfaces = [], [], {}, {}
    hardware, axes = [], {}

    def support(name):
        if name not in supports:
            raise ValueError(f"{key}: fit support {name} before this band and rerun.")
        if name not in meshes:
            meshes[name] = geometry(supports[name])
        return meshes[name]

    for index,record in enumerate(row["courses"]):
        ends = record.get("ends",[])
        if not record.get("closed") and len(ends)!=2:
            raise ValueError(f"{key}: record both sewn ends for course {index} and rerun.")
        over = record.get("over",row.get("over"))
        if over not in surfaces:
            surfaces[over] = Surface(support(over))
        surface = surfaces[over]
        guides = record.get("marks",[])
        closed = bool(record.get("closed"))
        misses = []
        if closed:
            samples = [anchor(support(over),camera,record.get("station") or guides[len(guides)//2],misses)]
        else:
            ordered = [ends[0],*guides,ends[1]]
            samples = [anchor(support(over if mark.get("piece",over) in FREE_ENDS else mark.get("piece",over)),camera,mark,misses) for mark in ordered]
        width = float(record["width_px"])/np.median([scale for _,scale in samples])
        if closed:
            path = ring(surface,samples[0][0],width)
        else:
            overlap = [float(ends[i]["overlap_px"])/samples[i][1] for i in (0,-1)]
            path = route(surface,[point for point,_ in samples],width,overlap)
        previous = np.vstack([part[0].vertices for part in parts]) if parts else None
        mesh, uv = solid(surface,path,width,previous,closed=closed)
        if closed:
            tangent = unit(np.roll(path,-1,0)-np.roll(path,1,0))
            axis = np.tile([0.,1.,0.],(len(path),1))
            normal = unit(np.cross(axis,tangent))
            normal *= np.sign(np.median(((path-path.mean(0))*normal).sum(1)))
            path = seat(surface,path,normal,width,closed=True)
            widths = gauges(path,images,camera,width)
        else:
            path,axis,normal = taut(surface,path,width,previous)
            widths = np.full(len(path),width)
            if (hit:=frame_hit(ends[0],width,images,camera,path)) is not None:
                frame,frame_uv = buckle(path[hit],axis[hit],normal[hit],width)
                hardware.append((frame,frame_uv,Image.new("RGB",(8,8),(85,78,70)),True))
        axes[index] = normal
        stretch(mesh,path,axis,normal,widths)
        edges = mesh.vertices.reshape(-1,28,3)[:,[14,27]]
        pixels = transfer(edges,camera,images,masks,closed,{},donor)
        # Remove painted highlights behind crossings and preserve one
        # leather swatch all the way around a closed course.
        field = pixels.astype(float)
        median = np.median(field,axis=(0,1))
        centered = field-np.median(field,axis=0,keepdims=True)
        field = median+np.clip(centered,-18,18)
        pixels = np.clip(field,0,255).astype("uint8")
        parts.append((mesh,uv,Image.fromarray(pixels),False))
        trace = dict(over=over,points=path,closed=closed,width_range_mm=[float(widths.min()*1000),float(widths.max()*1000)],misses=misses,order=index,ends=ends,width_mm=round(width*1000,3))
        seated_path(mesh,trace)
        paths.append(trace)
    if not paths:
        raise ValueError(f"{key}: record at least one course and rerun.")
    # Resolve sewn cross-course contacts after every support has its final
    # position. Two marks can coincide on paper yet be far apart in depth.
    for trace,(mesh,*_) in zip(paths,parts):
        for way,end in zip((1,-1),trace["ends"]):
            if "on_course" not in end:
                continue
            target = paths[end["on_course"]]
            site = np.asarray(trace["points"][0 if way==1 else -1])
            other = np.asarray(target["points"])
            distance = np.linalg.norm(other-site,axis=1)
            closest = int(distance.argmin())
            if distance[closest] > trace["width_mm"]/1000:
                raise ValueError(f"{key}: course misses its join by more than a width. Check the end marks and rerun.")
            if target["closed"] and way==-1:
                closest = underpass(mesh,trace["width_mm"]/1000,other,axes[target["order"]])
            else:
                join_end(mesh,way,other[closest],trace["width_mm"]/1000)
            trace["points"] = np.asarray(trace["points"])
            seated_path(mesh,trace)
            trace.setdefault("contacts",[]).append(dict(course=end["on_course"],station=closest,
                    shift_mm=round(1000*float(distance[closest]),2)))
    previous = []
    for trace,(mesh,*_) in zip(paths,parts):
        if not trace["closed"]:
            joins = {i:e["view"] for i,e in zip((0,-1),trace["ends"]) if "on_course" in e}
            trace["contact_stations"] = finish_contact(mesh,surfaces[trace["over"]],trace["width_mm"]/1000,previous,joins,camera)
            trace["points"] = np.asarray(trace["points"])
            seated_path(mesh,trace)
        previous.append(mesh.vertices)
        trace.update(audit(mesh,surfaces[trace["over"]],trace["closed"]))
    if preview:
        # Static review before skin weights are available. Do not use the
        # fitted-object filename, so the driver cannot stage this as bound.
        import trimesh
        folder.mkdir(parents=True,exist_ok=True)
        scene=trimesh.Scene()
        for i,(part,uv,image,metal) in enumerate(parts+hardware):
            part.visual=trimesh.visual.TextureVisuals(uv=uv,image=image)
            scene.add_geometry(part,geom_name=f"{key}.{i}")
        scene.export(str(folder/"preview.glb"))
        return
    doc = glbcheck._parse_glb_container(rig)[0]
    bones = [doc["nodes"][j]["name"] for j in doc["skins"][0]["joints"]]
    folder.mkdir(parents=True,exist_ok=True)
    weights = cloth_weights([supports[k] for k in meshes],bones,restrict_trunk=False)
    if weights is None:
        raise ValueError(f"{key}: bind a supporting surface to the rig and rerun.")
    export(rig,key,parts+hardware,folder/"object.glb",weights,None)
    line = dict(form="band",hardware=len(hardware),strip_width_mm=paths[0]["width_mm"],surface_paths=paths,fitting=False)
    (folder/"line.json").write_text(json.dumps(line,indent=1))
