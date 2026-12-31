"""Transfer the intact artwork of a closed panel along its drawn outline."""
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, binary_propagation
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
import trimesh

from capabilities.garmentextract.marks import project
from capabilities.retexture.raster import fill,sample
from garment_cut import _boundary
from ..skin_shell import unit
from .plate_panels import panel_contour, rendered_profile_steps, side_landmarks

MAX_REGION_RGB_ERROR = 27.
TURN_SCORE_TOLERANCE = .012


def bounds(mask):
    y,x = np.nonzero(mask)
    return np.array([[x.min(),y.min()],[x.max()+1,y.max()+1]])


class PanelDrawing:
    """Keep the original artwork and its registration to a calibrated view."""

    def __init__(self, image, registered, *, split=None):
        rgba = np.asarray(image.convert("RGBA"))
        self.rgb = rgba[:,:,:3]
        mask = rgba[:,:,3]>=128
        if not mask.any() or not registered.any():
            raise ValueError("The panel artwork needs a registered garment mask")
        small,large = bounds(registered),bounds(mask)
        self.scale = np.ptp(large,axis=0)/np.ptp(small,axis=0)
        self.offset = large[0]-self.scale*small[0]
        if split is not None:
            axis,side = split
            seam = axis*self.scale[0]+self.offset[0]
            mask &= (side*(np.arange(mask.shape[1])-seam)>0.)[None,:]
        self.mask = mask
        registered_rgb = np.zeros((*registered.shape,3),dtype=np.uint8)
        crop = Image.fromarray(self.rgb[large[0,1]:large[1,1],large[0,0]:large[1,0]])
        registered_rgb[small[0,1]:small[1,1],small[0,0]:small[1,0]] = np.asarray(
            crop.resize(tuple(np.ptp(small,axis=0)),Image.Resampling.LANCZOS))
        self.registered_rgb = registered_rgb
        outlines,_ = cv.findContours(mask.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
        self.outline = max(outlines,key=cv.contourArea)[:,0,:].astype(float)+.5
        self.nearest = distance_transform_edt(~mask,return_distances=False,return_indices=True)

    def native(self, xy):
        return np.asarray(xy)*self.scale+self.offset

    def colour(self, xy, *, exterior=None):
        mask = self.mask if exterior is None else exterior
        limit = np.asarray(mask.shape[::-1])
        indices = np.floor(xy).astype(int)
        x,y = np.clip(indices,0,limit-1).T
        inside = mask[y,x]&np.all((indices>=0)&(indices<limit),axis=1)
        nearest = self.nearest if exterior is None else distance_transform_edt(
            ~mask,return_distances=False,return_indices=True)
        xy = xy.copy()
        xy[~inside] = nearest[::-1,y[~inside],x[~inside]].T+.5
        opacity = sample(mask.astype(np.float32)[:,:,None],xy[:,0],xy[:,1])
        colour = sample(self.rgb*mask[:,:,None],xy[:,0],xy[:,1])
        return colour/np.maximum(.001,opacity)


def ordered_rim(faces):
    edge = _boundary(faces)
    after = dict(edge)
    loop = [int(edge[0,0])]
    while after[loop[-1]]!=loop[0]:
        loop.append(int(after[loop[-1]]))
    if len(loop)!=len(edge):
        raise ValueError("One artwork outline must describe one closed panel boundary")
    return np.asarray(loop)


def loop_arc(loop, first, last):
    return np.roll(loop,-first,axis=0)[:(last-first)%len(loop)+1]


def arclength(points):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]


def corner_pairs(target, source, landmarks, target_corners=None, target_ids=None):
    """Keep the authored landmark identities before ordering the edge spans."""
    if target_ids is None:
        query = landmarks if target_corners is None else target_corners
        target_ids = cKDTree(target).query(query)[1]
    source_ids = cKDTree(source).query(landmarks)[1]
    keep = np.ones(len(landmarks),bool)
    used_target,used_source = set(),set()
    for i,(a,b) in enumerate(zip(target_ids,source_ids)):
        if a in used_target or b in used_source:
            keep[i] = False
        else:
            used_target.add(a)
            used_source.add(b)
    source_ids,target_ids = source_ids[keep],target_ids[keep]
    if len(target_ids)<3:
        raise ValueError("At least three distinct corresponding panel corners are needed")
    order = np.argsort(target_ids)
    target_ids,source_ids = target_ids[order],source_ids[order]
    advance = (np.roll(source_ids,-1)-source_ids)%len(source)
    if advance.sum()!=len(source):
        source = source[::-1]
        source_ids = len(source)-1-source_ids
        advance = (np.roll(source_ids,-1)-source_ids)%len(source)
    if advance.sum()!=len(source):
        raise ValueError("The drawn corners do not occur in the same order on the panel")
    return source,target_ids,source_ids


def correspondence(target, source, landmarks, *, target_corners=None, edge_points=None):
    """Match known corners and carry each edge by its arc length."""
    source,a,b = corner_pairs(target,source,landmarks,target_corners)
    return carry_edges(target if edge_points is None else edge_points,source,a,b)


def carry_edges(edge_points, source, target_ids, source_ids):
    target = edge_points
    mapped = np.empty((len(target),source.shape[1]),dtype=float)
    indices = np.arange(len(target))
    for i,first in enumerate(target_ids):
        j = (i+1)%len(target_ids)
        edge = loop_arc(indices,first,target_ids[j])
        drawing = loop_arc(source,source_ids[i],source_ids[j])
        distance = arclength(edge_points[edge])
        source_distance = arclength(drawing)
        destination = distance*source_distance[-1]/max(distance[-1],1.e-8)
        mapped[edge] = np.column_stack([np.interp(destination,source_distance,drawing[:,axis])
                                        for axis in range(2)])
    return mapped


def extend_dirichlet(points, faces, rim, boundary, *, damping=0.):
    """Extend a fixed boundary with positive mean-value weights."""
    x,y = [],[]
    values = []
    for offset in range(3):
        a,b,c = np.roll(faces,-offset,axis=1).T
        ab,ac = points[b]-points[a],points[c]-points[a]
        lb,lc = np.linalg.norm(ab,axis=1),np.linalg.norm(ac,axis=1)
        dot = np.einsum("ij,ij->i",ab,ac)
        area = np.linalg.norm(np.cross(ab,ac),axis=1)
        weight = area/np.maximum(lb*lc+dot,1.e-13)
        x.extend((a,a))
        y.extend((b,c))
        values.extend((weight/np.maximum(lb,1.e-9),weight/np.maximum(lc,1.e-9)))
    adj = coo_matrix((np.concatenate(values),(np.concatenate(x),np.concatenate(y))),
                     shape=(len(points),len(points))).tocsr()
    laplace = diags((1.+damping)*np.asarray(adj.sum(axis=1)).ravel())-adj
    interior = np.setdiff1d(np.arange(len(points)),rim)
    mapped = np.empty((len(points),2))
    mapped[rim] = boundary
    if len(interior):
        mapped[interior] = spsolve(laplace[interior][:,interior],
                                   adj[interior][:,rim]@boundary)
    return mapped


def outline_uv(points, faces, projected, source, landmarks, *, chart_points=None, target_corners=None):
    """Map a flat or curved panel from one authored silhouette."""
    rim = ordered_rim(faces)
    boundary = correspondence(projected[rim],source.outline,source.native(landmarks),
                              target_corners=target_corners,edge_points=points[rim])
    chart_points = points if chart_points is None else chart_points
    return extend_dirichlet(chart_points,faces,rim,boundary)


def chart(points, centre):
    direction = unit(points-centre)
    forward = unit(direction.mean(axis=0)[None])[0]
    right = unit(np.cross(forward,[0.,1.,0.])[None])[0]
    up = np.cross(right,forward)
    return np.c_[direction@right,direction@up]/(direction@forward)[:,None]


def landmarks(mask, camera_column, sign=None):
    if sign is not None:
        path,corner = panel_contour(mask,camera_column,sign)
        chest = np.argmin(abs(path[:,0]-camera_column))
        return path[[0,1,corner,chest]]
    sides = []
    for side in (-1,1):
        path,corner = panel_contour(mask,camera_column,side,joined=True)
        sides.extend(path[[0,1,corner]])
    ys = np.flatnonzero(mask[:,int(camera_column)])
    return np.vstack((sides,[[camera_column,ys[0]],[camera_column,ys[-1]]]))


def ease(value):
    value = np.clip(value,0.,1.)
    return value**2*(3.-2.*value)


def profile_exterior(source):
    """Exclude the dark underside shown below the illustrated side rim."""
    mask = source.mask
    light = source.rgb.astype(np.float32)@[.2126,.7152,.0722]
    dark = light<.44*np.median(light[mask])
    rows = np.arange(len(mask))[:,None]
    # Follow the bottom-connected shadow only. The dark seam up the panel
    # remains part of the artwork.
    deepest_lit = np.where(mask&~dark,rows,-1).max(axis=0)
    return mask&(rows<=deepest_lit)


def profile_mapping(samples, camera, angle, seam, source, registered, exterior, *, normal=None):
    """Register the side artwork at the shared ridge and its two seam ends."""
    view = camera["views"][angle]
    seam_px,_ = project(seam,camera,view)
    pixels,_ = project(samples,camera,view)
    _,column,_ = side_landmarks(registered,source.registered_rgb,angle=="090")
    row_ids = np.flatnonzero(registered[:,int(column)])
    relative = (pixels[:,1]-seam_px[:,1].min())/max(1.,np.ptp(seam_px[:,1]))
    pixels[:,0] += column-np.mean(seam_px[:,0])
    xy = source.native(pixels)
    centre = int(source.native([[column,0.]])[0,0])
    visible = np.flatnonzero(exterior[:,centre])
    if len(visible)<2:
        visible = source.native([[column,row_ids[0]],[column,row_ids[-1]]])[:,1]
    xy[:,1] = visible[0]+relative*(visible[-1]-visible[0])
    rows = np.arange(len(exterior))[:,None]
    bottom = np.where(exterior,rows,-1).max(axis=0)
    columns = np.rint(xy[:,0]).astype(int).clip(0,exterior.shape[1]-1)
    xy[:,1] = np.minimum(xy[:,1],bottom[columns]-.75)
    x = np.rint(xy[:,0]).astype(int)
    y = np.rint(xy[:,1]).astype(int)
    valid = (x>=0)&(y>=0)&(x<source.mask.shape[1])&(y<source.mask.shape[0])
    valid[valid] &= exterior[y[valid],x[valid]]
    distance = cKDTree(seam).query(samples)[0]
    blend = ease((.036-distance)/.015)
    if normal is not None:
        facing = (1. if angle=="090" else -1.)*normal[:,0]
        blend *= ease((facing-abs(normal[:,2])-.05)/.35)
    return xy,blend*valid


def authored_relief(source, corners, outer_segments):
    """Separate the drawn warm-grey binding from cool scales in image space."""
    rgb = source.rgb.astype(np.float32)
    neutral = gaussian_filter(rgb[:,:,0]-rgb[:,:,2],1.8)
    luminance = rgb@[.2126,.7152,.0722]
    line = luminance<.74*gaussian_filter(luminance,4.)
    signal = source.mask&(neutral>5.)&~line
    shape = cv.morphologyEx(source.mask.astype(np.uint8),cv.MORPH_GRADIENT,np.ones((3,3),np.uint8)).astype(bool)
    near = cv.dilate(shape.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    border = binary_propagation(near&signal,mask=signal)
    if not border.any():
        return np.zeros(source.mask.shape,dtype=np.float32)
    rows,cols = np.nonzero(border)
    pixels = np.c_[cols,rows]+.5
    closest = cKDTree(source.outline).query(pixels)[1]
    tip_ids = cKDTree(source.outline).query(source.native(corners))[1] if len(corners) else np.empty(0,dtype=int)
    outline_ids = np.arange(len(source.outline))
    wide = np.zeros(len(outline_ids),bool)
    for start,end in tip_ids[np.asarray(outer_segments,dtype=int)].reshape(-1,2):
        arc = loop_arc(outline_ids,start,end)
        reverse = loop_arc(outline_ids,end,start)
        wide[arc if len(arc)<len(reverse) else reverse] = True
    on_outer = wide[closest]
    height = np.zeros(source.mask.shape,dtype=np.float32)
    height[rows,cols] = np.where(on_outer,.0015,.003)
    return gaussian_filter(height,1.6)


def drawing_regions(height, mask):
    return np.where(mask,np.where(height>=.0022,1,np.where(height>=.00035,2,0)),-1)


def region_errors(expected, rendered, category, mapped_category=None):
    errors = {}
    losses = []
    for index,name in enumerate(("scales","rim","strip")):
        keep = category==index
        if not keep.any():
            continue
        error = float(abs(expected[keep]-rendered[keep]).mean())
        row = {"mean_rgb_error":round(error,2),"pixels":int(np.count_nonzero(keep))}
        loss = error/255.
        if mapped_category is not None:
            wrong = float(np.mean(mapped_category[keep]!=index))
            row["wrong_region_percent"] = round(100.*wrong,2)
            loss += .33*wrong
        errors[name] = row
        losses.append(loss)
    return errors,float(np.mean(losses))


def compare_pairings(faces, projected, flat, source, corners, exact, height, preview=None):
    """Render every cyclic pairing in the drawing camera before choosing one."""
    rim = ordered_rim(faces)
    ring_index = np.full(len(projected),-1,dtype=int)
    ring_index[rim] = np.arange(len(rim))
    if np.any(ring_index[exact]<0):
        raise ValueError("An authored panel corner is not on its outline")
    # Named corners fix the unturned pairing. Loop order is only used to
    # traverse the corresponding edges, never to identify their endpoints.
    outline,a,b = corner_pairs(projected[rim],source.outline,source.native(corners),
                               target_ids=ring_index[exact])
    if len(a)!=len(corners):
        raise ValueError("Two named panel corners share a boundary vertex")
    # Work at the registered drawing resolution. Each candidate sees precisely
    # the same camera pixels, including the same silhouette discrepancies.
    placed = (projected-source.offset)/source.scale
    low = np.floor(placed.min(axis=0)).astype(int)-1
    span = np.ceil(placed.max(axis=0)).astype(int)-low+1
    hit,bary,_ = fill(placed[faces]-low,tuple(span))
    occupied = hit>=0
    y,x = np.nonzero(occupied)
    ref_uv = source.native(np.c_[x+.5,y+.5]+low)
    size = source.mask.shape
    xi = np.floor(ref_uv[:,0]).astype(int).clip(0,size[1]-1)
    yi = np.floor(ref_uv[:,1]).astype(int).clip(0,size[0]-1)
    category = drawing_regions(height,source.mask)
    keep = category[yi,xi]>=0
    if not keep.any():
        raise ValueError("The rendered panel does not overlap its registered drawing")
    wanted = source.colour(ref_uv[keep])
    region = category[yi[keep],xi[keep]]
    triangles = faces[hit[occupied][keep]]
    blend = bary[occupied][keep]
    chart_points = np.c_[flat,np.zeros(len(flat))]
    candidates,scores = [],[]
    for turn in range(len(b)):
        boundary = carry_edges(projected[rim],outline,a,np.roll(b,turn))
        delta = extend_dirichlet(chart_points,faces,rim,boundary-projected[rim],damping=.12)
        mapped = projected+delta
        uv = np.einsum("ij,ijk->ik",blend,mapped[triangles])
        got = source.colour(uv)
        qx = np.floor(uv[:,0]).astype(int).clip(0,size[1]-1)
        qy = np.floor(uv[:,1]).astype(int).clip(0,size[0]-1)
        kind = category[qy,qx]
        entry,score = region_errors(wanted,got,region,kind)
        candidates.append({"turn":turn,"score":round(score,5),"regions":entry})
        scores.append(score)
    winner = int(np.argmin(scores))
    for row,score in zip(candidates,scores):
        row["passes"] = bool(score<=scores[winner]+TURN_SCORE_TOLERANCE and
                             all(part["mean_rgb_error"]<=MAX_REGION_RGB_ERROR for part in row["regions"].values()))
    chosen_edge = carry_edges(projected[rim],outline,a,np.roll(b,winner))
    chosen = projected+extend_dirichlet(chart_points,faces,rim,chosen_edge-projected[rim],damping=.12)
    check = {"selected_turn":winner,"selected_passes":candidates[winner]["passes"],
             "one_step_rejected":not candidates[(winner+1)%len(candidates)]["passes"] and
                                 not candidates[(winner-1)%len(candidates)]["passes"],
             "turns":candidates}
    if preview is not None:
        images = []
        for uv in (None,chosen,projected+extend_dirichlet(
            chart_points,faces,rim,carry_edges(projected[rim],outline,a,np.roll(b,winner+1))-projected[rim],damping=.12)):
            board = np.full((*occupied.shape,3),219,dtype=np.uint8)
            board[y[keep],x[keep]] = wanted if uv is None else source.colour(
                np.einsum("ij,ijk->ik",blend,uv[triangles]))
            images.append(Image.fromarray(board))
        w,h = images[0].size
        montage = Image.new("RGB",(6*w,2*h+33),"#ddd")
        for index,(image,label) in enumerate(zip(images,("Drawing","Selected","One step turned"))):
            montage.paste(image.resize((2*w,2*h),Image.Resampling.NEAREST),(2*index*w,28))
            ImageDraw.Draw(montage).text((2*index*w+5,7),label,fill="#222")
        montage.save(preview)
    return chosen,check,(hit[occupied][keep],blend,wanted,region)


def paint_panels(shell, camera, masks, drawings, *, proof_dir=None):
    """Use intact native drawings and preserve the UV seams through binding."""
    if proof_dir is not None:
        proof_dir.mkdir(parents=True,exist_ok=True)
    faces = np.asarray(shell.metadata["plate_outer"])
    lining = np.asarray(shell.metadata["plate_inner"])
    points = np.asarray(shell.vertices)
    normals = np.asarray(shell.vertex_normals)
    centre = shell.metadata["plate_hull_centre"]
    panels = shell.metadata["panel_faces"]
    count = len(lining)
    start = 0
    chart_size = 2048
    size = 2*chart_size
    atlas = np.zeros((size,size,3),np.uint8)
    uv = np.full((len(shell.faces),3,2),.985)
    rises = np.zeros(count)
    rim = shell.metadata["mantle_rim_edges"]
    rim_index = None
    if shell.metadata.get("even_raised_rim"):
        a,b = rim.T
        rails = lining[a,None]+np.linspace(0.,1.,6)[None,:,None]*(lining[b]-lining[a])[:,None]
        rim_index = cKDTree(rails.reshape(-1,3))
    reports = {}
    sides = {angle:PanelDrawing(drawings[angle],masks[angle])
             for angle in ("090","270") if angle in drawings}
    exteriors = {angle:profile_exterior(side) for angle,side in sides.items()}
    side_relief = {angle:authored_relief(side,[],[]) for angle,side in sides.items()}
    for index,(name,nfaces) in enumerate(panels.items()):
        angle = "180" if name=="Rear" else "000"
        view = camera["views"][angle]
        sign = None if angle=="180" else (1 if index==0 else -1)
        split = None if sign is None else (view["axis_column"],sign)
        source = PanelDrawing(drawings[angle],masks[angle],split=split)
        corners = landmarks(masks[angle],view["axis_column"],sign)
        panel = faces[start:start+nfaces]
        ids,local = np.unique(panel,return_inverse=True)
        local = local.reshape(-1,3)
        flat = chart(lining[ids],centre)
        xy,_ = project(lining[ids],camera,view)
        # Each vertex uses the same image coordinates for colour and relief.
        outer = [(1,2)] if sign is not None else [(1,2),(4,5)]
        height = authored_relief(source,corners,outer)
        exact = np.searchsorted(ids,shell.metadata["panel_corners"][name])
        preview = None if proof_dir is None else proof_dir/f"{name.lower().replace(' ','-')}.png"
        native,registration,audit = compare_pairings(local,source.native(xy),flat,
                                                source,corners,exact,height,preview)
        own_rise = sample(height[:,:,None],native[:,0],native[:,1])[:,0]
        for profile,side in sides.items():
            seam = shell.metadata.get("shoulder_seams",{}).get(profile)
            if seam is None:
                continue
            direction = 1. if profile=="090" else -1.
            side_ids = np.flatnonzero(direction*lining[ids,0]>0.)
            side_uv,weight = profile_mapping(lining[ids[side_ids]],camera,profile,seam,side,
                                             masks[profile],exteriors[profile],normal=normals[ids[side_ids]])
            from_side = sample(side_relief[profile][:,:,None],side_uv[:,0],side_uv[:,1])[:,0]
            own_rise[side_ids] += (from_side-own_rise[side_ids])*weight
        if rim_index is not None:
            space = rim_index.query(lining[ids])[0]
            fixed = np.clip((.008-space)/.003,0.,1.)
            own_rise = np.maximum(own_rise,.003*fixed**2*(3.-2.*fixed))
        rises[ids] = np.maximum(rises[ids],own_rise)
        flat = (flat-flat.min(0))*(chart_size-24)/np.ptp(flat,axis=0).max()+12
        triangles = flat[local]
        hit,weights,_ = fill(triangles,(chart_size,chart_size))
        occupied = hit>=0
        selected = hit[occupied]
        bary = weights[occupied]
        pixels = np.einsum("ij,ijk->ik",bary,native[local[selected]])
        colours = source.colour(pixels)
        samples = np.einsum("ij,ijk->ik",bary,lining[panel[selected]])
        normal = unit(np.einsum("ij,ijk->ik",bary,normals[panel[selected]]))
        side_texels = 0
        for profile,side in sides.items():
            seam = shell.metadata.get("shoulder_seams",{}).get(profile)
            if seam is None:
                continue
            side_sign = 1 if profile=="090" else -1
            eligible = np.flatnonzero((side_sign*samples[:,0]>0.)&(side_sign*normal[:,0]>.30))
            if not len(eligible):
                continue
            side_xy,blend = profile_mapping(samples[eligible],camera,profile,seam,side,
                                            masks[profile],exteriors[profile],normal=normal[eligible])
            used = blend>0.
            strip = side.colour(side_xy[used],exterior=exteriors[profile])
            dest = eligible[used]
            match = (blend[used]>.05)&(blend[used]<.55)
            if match.any():
                adjustment = np.clip(np.median((colours[dest[match]]-strip[match]).mean(axis=1)),-15.,15.)
                strip += adjustment
            colours[dest] += (strip-colours[dest])*blend[used,None]
            side_texels += len(dest)
        if rim_index is not None:
            rim_space = rim_index.query(samples)[0]
            raised = np.clip((.0075-rim_space)/.0023,0.,1.)
            rgb = source.rgb[(height>.0024)&source.mask]
            if len(rgb):
                # Sample the real lithic strip, preserving local atlas grain.
                median = np.median(rgb,axis=0)
                band = median+(colours-colours.mean(axis=1)[:,None])*.35
                colours += (band-colours)*raised[:,None]
        tile = np.zeros((chart_size,chart_size,3),np.uint8)
        tile[occupied] = np.clip(colours,0,255).astype(np.uint8)
        pad = distance_transform_edt(~occupied,return_distances=False,return_indices=True)
        tile[~occupied] = tile[tuple(pad[:,~occupied])]
        projected_faces,projected_bary,reference,regions = audit
        check_uv = np.einsum("ij,ijk->ik",projected_bary,triangles[projected_faces])
        checked = sample(tile,check_uv[:,0],check_uv[:,1])
        registration["delivered_regions"],_ = region_errors(reference,checked,regions)
        registration["passes"] = (registration["selected_passes"] and registration["one_step_rejected"]
                                   and all(region["mean_rgb_error"]<=MAX_REGION_RGB_ERROR
                                           for region in registration["delivered_regions"].values()))
        a,b = (index%2)*chart_size,(index//2)*chart_size
        atlas[b:b+chart_size,a:a+chart_size] = tile
        uv[start:start+nfaces] = (triangles+[a,b])/size
        reports[name] = {"drawing":angle,"direct_texels":len(samples),"side_transition_texels":side_texels,"pairing_check":registration}
        start += nfaces
    atlas[-128:,-128:] = [62,61,59]
    uv[:,:,1] = 1.-uv[:,:,1]
    final = points.copy()
    final[:count] += normals[:count]*rises[:,None]
    final[2*count:] += .5*normals[rim[:,0]]*rises[rim[:,0],None]
    if profile_limits := shell.metadata.get("profile_limits"):
        groups = np.r_[np.arange(count),np.arange(count),rim[:,0]]
        for _ in range(4):
            adjustment = rendered_profile_steps(final,shell.faces,camera,profile_limits,groups,count)
            if abs(adjustment).max(initial=0.)<.0003:
                break
            final[:,2] += adjustment[groups]
    shell.vertices = final
    shell.vertex_normals = normals
    material = trimesh.visual.material.PBRMaterial(
        name="Drawn scale leather",baseColorTexture=Image.fromarray(atlas),
        metallicFactor=0.,roughnessFactor=.76)
    visual = trimesh.visual.TextureVisuals(uv=uv.reshape(-1,2),material=material)
    vertex_ids = np.asarray(shell.faces).ravel()
    painted = trimesh.Trimesh(final[vertex_ids],np.arange(len(vertex_ids)).reshape(-1,3),
                              visual=visual,process=False,vertex_normals=normals[vertex_ids])
    painted.metadata["paint_source_vertices"] = vertex_ids
    painted.metadata["plate_lining_faces"] = painted.faces[len(faces):2*len(faces)]
    return painted,{"panel_sources":reports,"atlas_size":size,"narrow_rim_mm":3.,"outer_strip_mm":1.5}
