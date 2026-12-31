"""Build rigid shoulder plates from closed drawing contours and shared seams."""
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree, Delaunay, QhullError
import trimesh

from capabilities.garmentextract.marks import project
from capabilities.garmentextract.projection import image_adjustment
from capabilities.retexture.raster import fill
from garment_cut import _boundary
from ..skin_shell import close_rim, unit, verify_shell
from .stiff_collar import closest_support


def camera_axes(camera, view):
    yaw,tilt = np.deg2rad([view["turn"],view["tilt_down_degrees"]])
    toward = np.array([np.sin(yaw),0.,np.cos(yaw)])
    right = np.array([np.cos(yaw),0.,-np.sin(yaw)])
    vertical = np.array([0.,1.,0.])
    eye = camera["distance_m"]*toward+camera["height_m"]*vertical
    depth = -np.cos(tilt)*toward-np.sin(tilt)*vertical
    up = np.cos(tilt)*vertical-np.sin(tilt)*toward
    return eye,right,up,depth


def camera_rays(pixels, camera, view):
    eye,right,up,depth = camera_axes(camera,view)
    x,y = image_adjustment(np.asarray(pixels).reshape(-1,2), view, inverse=True).T
    focal = view["focal_pixels"]
    return eye,depth+((x-view["axis_column"])/focal)[:,None]*right+((view["middle_row"]-y)/focal)[:,None]*up


def side_pinned(pixels, side_columns, camera, primary, side):
    """Resolve a primary ray at the side camera's marked column."""
    eye,ray = camera_rays(pixels,camera,primary)
    side_eye,right,_,depth = camera_axes(camera,side)
    coefficient = (np.asarray(side_columns)-side["axis_column"])/side["focal_pixels"]
    planes = right-coefficient[:,None]*depth
    incidence = np.einsum("ij,ij->i",planes,ray)
    if np.any(abs(incidence)<.15):
        raise ValueError("The side and main views are too nearly parallel to locate a shoulder seam")
    station = (planes@(side_eye-eye))/incidence
    return eye+station[:,None]*ray


def panel_contour(mask, axis, sign, *, joined=False):
    """Find the neck, lower corner and outer shoulder of one closed half plate."""
    columns = np.arange(mask.shape[1])[None,:]
    chosen = mask & (sign*(columns-axis)>=-.25)
    contours,_ = cv.findContours(chosen.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("The shoulder drawing needs an outline on each side of its centre")
    outline = max(contours,key=cv.contourArea)
    width = float(np.ptp(outline[:,0,0]))
    path = cv.approxPolyDP(outline,max(.8,.004*width),True).reshape(-1,2).astype(float)+.5
    if joined:
        path[abs(path[:,0]-axis)<1.1,0] = axis
    reach = sign*(path[:,0]-axis)
    shoulder = int(np.argmax(reach))
    # The crown is the highest interior corner. The lower front or rear corner
    # can be shared by several pixels along a short, straight drawing edge.
    possible = np.flatnonzero(reach<.72*reach.max())
    neck = int(possible[np.argmin(path[possible,1])])
    lower = int(np.argmax(path[:,1]))
    if len(path)<4 or len({shoulder,neck,lower})!=3:
        raise ValueError("A plate outline needs three distinct neck, shoulder and lower landmarks")
    path = np.roll(path,-neck,axis=0)
    shoulder,lower = (shoulder-neck)%len(path),(lower-neck)%len(path)
    if lower<shoulder:
        path = np.r_[path[:1],path[:0:-1]]
        shoulder,lower = len(path)-shoulder,len(path)-lower
    # Drop the original top arc in favour of one shared shoulder line.
    path = np.vstack((path[0],path[shoulder:]))
    return path,lower-shoulder+1


def side_landmarks(mask, rgba, front_on_left):
    """Read the upright shoulder seam and fore and aft tips in a profile."""
    cols = np.flatnonzero(mask.any(axis=0))
    if len(cols)<30:
        raise ValueError("The profile drawing needs a visible shoulder opening")
    depth = np.where(mask,np.arange(mask.shape[0])[:,None],-1).max(axis=0)[cols]
    edge = gaussian_filter1d(depth.astype(float),1.6)
    count = len(cols)
    leading = np.arange(count//3)
    trailing = np.arange(2*count//3,count)
    low_front,low_rear = leading[np.argmax(edge[leading])],trailing[np.argmax(edge[trailing])]
    middle = np.arange(count//3,3*count//4)
    crest = int(middle[np.argmin(edge[middle])])
    if rgba is not None and rgba.shape[:2]==mask.shape:
        rgb = np.asarray(rgba)[:,:,:3].astype(float)
        light = rgb@[.2126,.7152,.0722]
        top = np.where(mask,np.arange(len(mask))[:,None],len(mask)).min(axis=0)[cols]
        pitch = max(2,round(count*.014))
        trials = []
        for candidate in middle:
            x = int(cols[candidate])
            if x<pitch or x+pitch>=mask.shape[1]:
                continue
            lo,hi = int(top[candidate]+4),int(depth[candidate]-4)
            if hi-lo<12:
                continue
            profile = .5*(light[lo:hi,x-pitch]+light[lo:hi,x+pitch])-light[lo:hi,x]
            kept = mask[lo:hi,x-pitch]&mask[lo:hi,x]&mask[lo:hi,x+pitch]
            if kept.sum()>.7*(hi-lo):
                score = np.mean(np.maximum(0.,profile[kept]))-.10*abs(candidate-crest)
                trials.append((score,int(candidate)))
        if trials:
            crest = max(trials)[1]
    if not front_on_left:
        low_front,low_rear = low_rear,low_front
    return float(cols[low_front]+.5),float(cols[crest]+.5),float(cols[low_rear]+.5)


def cross2(a, b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def polygon_triangles(points):
    """Triangulate the closed outline with its sharp corners intact."""
    area = np.sum(cross2(points,np.roll(points,-1,axis=0)))
    loop = list(range(len(points))) if area>0 else list(range(len(points)-1,-1,-1))
    result = []
    while len(loop)>3:
        for i,j in enumerate(loop):
            a,b,c = loop[i-1],j,loop[(i+1)%len(loop)]
            triangle = points[[a,b,c]]
            edges = np.roll(triangle,-1,axis=0)-triangle
            if cross2(edges[0],edges[1])<=1.e-6:
                continue
            other = [k for k in loop if k not in (a,b,c)]
            tests = cross2(edges[None,:,:],points[other,None,:]-triangle[None,:,:])
            if np.any((tests>=-1.e-7).all(axis=1)):
                continue
            result.append((a,b,c))
            loop.pop(i)
            break
        else:
            raise ValueError("The drawn shoulder plate outline crosses itself")
    result.append(loop)
    return np.asarray(result)


def nearby_corner(point, camera, main, oblique, image):
    """Read a short oblique match along the primary ray through a drawn corner."""
    eye = camera_axes(camera,main)[0]
    ray = unit((point-eye)[None])[0]
    grey = cv.cvtColor(np.asarray(image)[:,:,:3],cv.COLOR_RGB2GRAY)
    response = cv.cornerMinEigenVal(grey,blockSize=7)
    positive = response[response>0.]
    if not len(positive):
        return point
    scale = float(np.percentile(positive,90))
    def score(offset):
        xy,_ = project((point+offset*ray)[None],camera,oblique)
        x,y = np.round(xy[0]).astype(int)
        if not (2<=x<response.shape[1]-2 and 2<=y<response.shape[0]-2):
            return 1.
        return .32*(offset/.030)**2-np.clip(response[y-1:y+2,x-1:x+2].max()/scale,0,3)
    candidates = np.linspace(-.030,.030,25)
    best = min(candidates,key=score)
    if score(best)<score(0.)-.25:
        return point+best*ray
    return point



class ShoulderHull:
    """A rounded convex envelope of the upper coat and collar."""

    def __init__(self, supports, camera, masks, gap):
        primary = [("000",camera["views"]["000"]),("180",camera["views"]["180"])]
        stock = []
        for support in supports:
            selected = np.zeros(len(support.vertices),dtype=bool)
            for name,view in primary:
                px,_ = project(support.vertices,camera,view)
                top,bottom = np.flatnonzero(masks[name].any(axis=1))[[0,-1]]
                selected |= (px[:,1]>=top-6)&(px[:,1]<=bottom+32)
            stock.append(support.vertices[selected])
        cloud = np.vstack(stock)
        if len(cloud)<4:
            raise ValueError("No worn shoulder or collar surface projects near the plate")
        self.normals = trimesh.creation.icosphere(subdivisions=2).vertices
        self.skin = np.max(cloud@self.normals.T,axis=0)
        self.centre = np.mean(cloud,axis=0)
        self.radius = np.linalg.norm(cloud-self.centre,axis=1).max()+.050
        self.rounding = .0038
        # Calibrate the rounded hull to the same physical clearance as the
        # unrounded support planes. Use a coarse surface, not individual folds.
        peak = 0.
        for start in range(0,len(cloud),512):
            plane = (cloud[start:start+512]@self.normals.T-self.skin)/self.rounding
            peak = max(peak,self.rounding*float(logsumexp(plane,axis=1).max()))
        self.enclosed_surface = peak
        self.gap = gap+peak

    def rays(self, eyes, direction, **options):
        result = []
        for start in range(0,len(direction),256):
            rays = direction[start:start+256]
            batch = np.broadcast_to(eyes,direction.shape)[start:start+256]
            result.append(self._rays(batch,rays,**options))
        return np.vstack(result)

    def gradient(self, points):
        result = []
        for start in range(0,len(points),512):
            plane = (points[start:start+512]@self.normals.T-self.skin)/self.rounding
            weights = np.exp(plane-logsumexp(plane,axis=1)[:,None])
            result.append(unit(weights@self.normals))
        return np.vstack(result)

    def outside(self, points):
        """Return the plate to the convex hull after blending across the seam."""
        fitted = points.copy()
        for first in range(0,len(points),512):
            section = fitted[first:first+512]
            for _ in range(5):
                q = (section@self.normals.T-self.skin)/self.rounding
                field = logsumexp(q,axis=1)
                need = self.gap-self.rounding*field
                if need.max()<.00005:
                    break
                normal = np.exp(q-field[:,None])@self.normals
                section += np.maximum(need,0.)[:,None]*normal/np.maximum(
                    .10,np.einsum("ij,ij->i",normal,normal))[:,None]
        return fitted

    def radial(self, direction):
        """Evaluate the same smooth envelope in a single shoulder chart."""
        result = []
        origin = self.centre@self.normals.T-self.skin
        for first in range(0,len(direction),256):
            rays = direction[first:first+256]
            slope = rays@self.normals.T
            low = np.zeros(len(rays))
            high = np.full(len(rays),self.radius)
            for _ in range(24):
                station = (low+high)*.5
                planes = (origin+station[:,None]*slope)/self.rounding
                outside = self.rounding*logsumexp(planes,axis=1)>self.gap
                low = np.where(outside,low,station)
                high = np.where(outside,station,high)
            result.append(self.centre+rays*((low+high)*.5)[:,None])
        return np.vstack(result)

    def _rays(self, eye, direction, *, overflow=0.):
        base = eye@self.normals.T-self.skin
        along = direction@self.normals.T
        middle = np.einsum("ij,ij->i",self.centre-eye,direction)
        lo,hi = middle-self.radius,middle+self.radius

        def field(distance):
            values = base+distance[:,None]*along
            return self.rounding*logsumexp(values/self.rounding,axis=1)

        # The minimum is well-defined even when a drawn shoulder corner projects
        # outside the hull. Continue at the tangent depth instead of a hit on
        # an unrelated side of the body.
        for _ in range(32):
            left,right = (2*lo+hi)/3.,(lo+2*hi)/3.
            high = field(left)<field(right)
            lo = np.where(high,lo,left)
            hi = np.where(high,right,hi)
        tangent = (lo+hi)*.5
        near,far = middle-self.radius,tangent.copy()
        limit = self.gap+overflow
        for _ in range(26):
            trial = (near+far)*.5
            outside = field(trial)>limit
            near = np.where(outside,trial,near)
            far = np.where(outside,far,trial)
        return eye+((near+far)*.5)[:,None]*direction


def shoulder_seam(front, side_column, profile, camera, main, hull):
    """Seat the profile's marked upright seam on the same hull as both plates."""
    rays = side_pinned(front[:2],[side_column,side_column],camera,main,profile)
    across = np.linspace(rays[0,0],rays[1,0],33)
    # The side column determines position in depth at each lateral station.
    side_eye,right,_,depth = camera_axes(camera,profile)
    ratio = (side_column-profile["axis_column"])/profile["focal_pixels"]
    normal = right-ratio*depth
    z = ((side_eye[0]-across)*normal[0]+(side_eye[1]-rays[:,1].mean())*normal[1])/normal[2]
    z += side_eye[2]
    eyes = np.c_[across,np.full(len(across),hull.centre[1]+2*hull.radius),z]
    direction = np.broadcast_to([0.,-1.,0.],eyes.shape)
    return hull.rays(eyes,direction)


def rear_outline(parts, axis):
    """Use one rear outline through both banks without a centre material seam."""
    paths = []
    centres = []
    for path in parts:
        middle = np.flatnonzero(np.abs(path[:,0]-axis)<1.1)
        if len(middle)<2:
            raise ValueError("The rear plate has no continuous drawn centre")
        bottom,top = int(middle[0]),int(middle[-1])
        paths.append(np.r_[path[top+1:],path[:bottom]])
        centres.append(path[[bottom,top],1])
    centre = np.c_[np.full(2,axis),np.mean(centres,axis=0)]
    outline = np.r_[centre[1:2],paths[0],centre[:1],paths[1][::-1]]
    return outline


def profile_edge(path, outline, start, stop, profile, mask, columns, camera, main, hull):
    """Guide the outside rim with the profile's lower arc between its corners."""
    count = len(path)
    forward = (stop-start)%count
    backward = (start-stop)%count
    step = 1 if forward<backward else -1
    chain = (start+step*np.arange(min(forward,backward)+1))%count
    if len(chain)<2:
        return {}
    front = path[chain]
    length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(front,axis=0),axis=1))]
    lower = np.where(mask,np.arange(len(mask))[:,None],-1).max(axis=0)
    valid = np.flatnonzero(lower>=0)
    lower = gaussian_filter1d(np.interp(np.arange(mask.shape[1]),valid,lower[valid]),2.)
    adjusted,raw_curve = {},[]
    guide = outline[chain].copy()
    end_pixels,_ = project(guide[[0,-1]],camera,profile)
    x_range = [columns[0],float(end_pixels[1,0])]
    if abs(x_range[1]-x_range[0])<8.:
        x_range[1] = columns[1]
    correction = end_pixels[:,1]-np.interp(x_range,np.arange(len(lower)),lower)
    edge_steps = 6
    for j in range(len(chain)-1):
        t = np.linspace(0.,1.,edge_steps+1)
        u = (length[j]+t*(length[j+1]-length[j]))/length[-1]
        x = x_range[0]+u*(x_range[1]-x_range[0])
        row = np.interp(x,np.arange(len(lower)),lower)
        row += (1.-u)**4*correction[0]+u**4*correction[1]
        side_pixels = np.c_[x,row]
        eye,rays = camera_rays(side_pixels,camera,profile)
        target = hull.rays(eye,unit(rays))
        source = guide[j]+t[:,None]*(guide[j+1]-guide[j])
        share = np.minimum(1.,np.minimum(18.*u,3.5*(1.-u)))
        share = .95*share**2*(3.-2.*share)
        curve = hull.outside(source+(target-source)*share[:,None])
        main_px,_ = project(curve,camera,main)
        authored,_ = project(source,camera,main)
        delta = main_px-authored
        distance = np.linalg.norm(delta,axis=1)
        amount = np.clip((u-.67)/.26,0.,1.)
        amount = amount**2*(3.-2.*amount)
        permitted = 43.-35.*amount
        held = authored+delta*np.minimum(1.,permitted/np.maximum(distance,1.e-6))[:,None]
        main_eye,main_rays = camera_rays(held,camera,main)
        ray = unit(main_rays)
        ray_depth = np.einsum("ij,ij->i",curve-main_eye,ray)
        curve = hull.outside(main_eye+ray_depth[:,None]*ray)
        if j==0:
            curve[0] = guide[0]
        raw_curve.append(curve if j==0 else curve[1:])
    raw = np.vstack(raw_curve)
    sigma = max(.8,.07*(len(raw)-1))
    fair = gaussian_filter1d(raw,sigma,axis=0,mode="nearest")
    station = np.linspace(0.,1.,len(raw))
    hold = np.minimum(1.,8.*np.minimum(station,1.-station))
    fair = hull.outside(raw+(fair-raw)*hold[:,None])
    for j,(a,b) in enumerate(zip(chain[:-1],chain[1:])):
        curve = fair[edge_steps*j:edge_steps*(j+1)+1]
        if step>0:
            adjusted[a] = curve[1:-1]
        else:
            adjusted[b] = curve[-2:0:-1]
        if j+1<len(chain)-1:
            outline[b] = curve[-1]
    return adjusted


def inside_outline(points, outline):
    """Even–odd containment for the closed plate chart."""
    x,y = np.asarray(points).T
    count = np.zeros(len(x),dtype=bool)
    for a,b in zip(outline,np.roll(outline,-1,axis=0)):
        if abs(b[1]-a[1])<1.e-12:
            continue
        across = (a[1]>y)!=(b[1]>y)
        edge = a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1])
        count ^= across&(x<edge)
    return count


def regular_chart(chart, extension):
    """Mesh the interior with short edges while keeping all authored corners."""
    # Subdivide each marked edge identically on either side of a shared seam.
    samples = np.arange(8)/8.
    after = np.roll(chart,-1,axis=0)
    border = (chart[:,None,:]+samples[None,:,None]*(after-chart)[:,None,:]).reshape(-1,2)
    rim_extra = (extension[:,None]+samples[None,:]*(np.roll(extension,-1)-extension)[:,None]).ravel()
    spacing = .028
    x,y = (np.arange(low,high+spacing,spacing) for low,high in zip(chart.min(0),chart.max(0)))
    grid = np.stack(np.meshgrid(x,y),axis=-1)
    grid[1::2,:,0] += spacing*.5
    candidates = grid.reshape(-1,2)
    near = cKDTree(border).query(candidates)[0]
    inner = candidates[(near>spacing*.36)&inside_outline(candidates,chart)]
    points = np.vstack((border,inner))
    try:
        triangles = Delaunay(points).simplices
        triangles = triangles[inside_outline(points[triangles].mean(axis=1),chart)]
        pairs = np.sort(trimesh.geometry.faces_to_edges(triangles),axis=1)
        unique,count = np.unique(pairs,return_counts=True,axis=0)
        rim = unique[count==1]
        indices = np.arange(len(border))
        expected = np.sort(np.c_[indices,np.roll(indices,-1)],axis=1)
        if set(map(tuple,rim))==set(map(tuple,expected)):
            distance,nearest = cKDTree(border).query(inner)
            interior_extra = rim_extra[nearest]*np.exp(-(distance/.14)**2)
            return np.c_[points,np.r_[rim_extra,interior_extra]],triangles
    except QhullError:
        pass
    points = np.c_[chart,extension]
    triangles = polygon_triangles(chart)
    for _ in range(3):
        points,triangles = trimesh.remesh.subdivide(points,triangles)
    return points,triangles


def plate_surface(path, seam_lines, edge_guides, camera, view, hull, *, throat=None):
    """Mesh the plate on a radial chart, with its outline and seam as boundaries."""
    eye,rays = camera_rays(path,camera,view)
    directions = unit(rays)
    outline = hull.rays(eye,directions)
    if throat is not None:
        index,station = throat
        outline[index] = eye+station*directions[index]
    seams = {}
    for first,last,line in seam_lines:
        outline[first],outline[last] = line[0],line[-1]
        if (first+1)%len(path)==last:
            seams[first] = line[4:-1:4]
        elif (last+1)%len(path)==first:
            seams[last] = line[-5:0:-4]
        else:
            raise ValueError("The drawn outline does not meet its shoulder seam")
    edges = {}
    for start,stop,profile,mask,columns,oblique in edge_guides:
        if oblique is not None:
            secondary,image = oblique
            corner = nearby_corner(outline[stop],camera,view,secondary,image)
            outline[stop] = hull.outside(corner[None])[0]
        edges.update(profile_edge(path,outline,start,stop,profile,mask,columns,camera,view,hull))
    extra = {**edges,**seams}
    chunks = [np.vstack((point,extra[i])) if i in extra else point[None]
              for i,point in enumerate(outline)]
    offsets = np.r_[0,np.cumsum([len(chunk) for chunk in chunks])]
    seam_edges = [(a,(a+1)%offsets[-1]) for i in seams
                  for a in range(offsets[i],offsets[i+1])]
    perimeter = np.vstack(chunks)
    directions = unit(perimeter-hull.centre)
    authored_radius = np.linalg.norm(perimeter-hull.centre,axis=1)
    hull_radius = np.linalg.norm(hull.radial(directions)-hull.centre,axis=1)
    extension = np.clip(authored_radius-hull_radius,0.,.031)
    forward = unit(np.mean(directions,axis=0)[None])[0]
    right = unit(np.cross(forward,[0.,1.,0.])[None])[0]
    up = np.cross(right,forward)
    direction_depth = directions@forward
    if np.any(direction_depth<.05):
        raise ValueError("The plate outline folds behind its shoulder chart")
    chart = np.c_[directions@right,directions@up]/direction_depth[:,None]
    pixels,triangles = regular_chart(chart,extension)
    directions = unit(forward+pixels[:,0,None]*right+pixels[:,1,None]*up)
    points = hull.radial(directions)
    rim_mask = np.unique(_boundary(triangles))
    rim_dist = cKDTree(pixels[rim_mask,:2]).query(pixels[:,:2])[0]
    extension_decay = np.exp(-(rim_dist/.14)**2)
    points += (pixels[:,2]*extension_decay)[:,None]*directions
    for first,last in seam_edges:
        edge = chart[last]-chart[first]
        relative = pixels[rim_mask,:2]-chart[first]
        along = relative@edge/(edge@edge)
        on_segment = (abs(cross2(edge,relative))<1.e-8)&(along>=-1.e-7)&(along<=1.+1.e-7)
        canonical = np.rint(8*along[on_segment])/8.
        line = perimeter[first]+canonical[:,None]*(perimeter[last]-perimeter[first])
        points[rim_mask[on_segment]] = hull.radial(unit(line-hull.centre))
    surface = trimesh.Trimesh(points,triangles,process=False)
    if np.median(surface.face_normals@forward)<0.:
        triangles = triangles[:,::-1]
    authored_ids = cKDTree(pixels[:,:2]).query(chart[offsets[:-1]])[1]
    return points,triangles,authored_ids


def lining_gaps(points, faces, supports, hull):
    """Measure clearance on points and in the interiors of plate triangles."""
    triangles = points[faces]
    samples = np.vstack([points,triangles.mean(axis=1),
                         *(triangles[:,i]*.50+triangles[:,(i+1)%3]*.25+
                           triangles[:,(i+2)%3]*.25 for i in range(3))])
    distances = []
    for support in supports:
        _,distance,_ = closest_support(support,samples)
        distances.append(distance)
    minimum_distance = np.minimum.reduce(distances)
    bounds = []
    for start in range(0,len(samples),512):
        plane = (samples[start:start+512]@hull.normals.T-hull.skin)/hull.rounding
        bounds.append(hull.rounding*logsumexp(plane,axis=1)-hull.enclosed_surface)
    lower_bound = np.concatenate(bounds)
    return {"sample_count":len(samples),
            "minimum_lining_gap_mm":round(1000*float(minimum_distance.min()),3),
            "lining_samples_below_margin":int(np.count_nonzero(minimum_distance<.004)),
            "minimum_convex_clearance_bound_mm":round(1000*float(lower_bound.min()),3),
            "uncertified_lining_samples":int(np.count_nonzero(lower_bound<.004))}


def close_assembled_plates(drafts, hull, thickness):
    """Weld the exact shoulder joints before thickening the finished shell."""
    vertices,triangles,labels = [],[],[]
    offset = 0
    for name,(points,faces) in drafts.items():
        vertices.append(points)
        triangles.append(faces+offset)
        labels.extend([name]*len(faces))
        offset += len(points)
    outer = trimesh.Trimesh(np.vstack(vertices),np.vstack(triangles),process=False)
    outer.merge_vertices(digits_vertex=7)
    good = outer.unique_faces()&outer.nondegenerate_faces(height=1.e-9)
    outer.update_faces(good)
    labels = np.asarray(labels)[good]
    rim = _boundary(outer.faces)
    colour = np.tile([146,146,146,255],(len(outer.vertices),1))
    normals = outer.vertex_normals.copy()
    weak = np.linalg.norm(normals,axis=1)<.5
    if weak.any():
        # Opposing normals can cancel at the welded shoulder seam.
        # Borrow the neighbouring direction so the lining cannot touch the face.
        sound = np.flatnonzero(~weak)
        _,neighbor = cKDTree(outer.vertices[sound]).query(outer.vertices[weak])
        normals[weak] = normals[sound[neighbor]]
    shell,_ = close_rim(outer.vertices,normals,outer.faces,rim,
                        np.full(len(outer.vertices),thickness),colour,gap=0.,
                        rolled=np.ones(len(outer.vertices)),rim_radius=.0007)
    a,b = rim.T
    side = unit(np.cross(outer.vertices[b]-outer.vertices[a],normals[a]))
    shell.vertex_normals = np.vstack((normals,-normals,side))
    verify_shell(shell)
    if len(shell.split(only_watertight=False))!=1:
        raise ValueError("The shoulder seam did not join the panels into one shell")
    shell.metadata.update(plate_outer=outer.faces,plate_inner=outer.vertices,
                          mantle_lining=outer.vertices,mantle_outer=np.arange(len(outer.faces)),
                          mantle_rim_edges=rim,plate_hull_centre=hull.centre,
                          panel_faces={name:int(np.count_nonzero(labels==name)) for name in drafts})
    return shell


def oblique_hint(camera, drawings, angle):
    view = camera["views"].get(angle)
    return (view,drawings[angle]) if view is not None and angle in drawings else None


def drawn_front_cut(camera, view, paths, corners, throats, seams, drafts, hull):
    """Constrain the outer front rim to its three straight drawing edges."""
    for name,path,corner,throat,seam in zip(("Front left","Front right"),paths,
                                           corners,throats,seams):
        points,faces = drafts[name]
        pixels,_ = project(points,camera,view)
        outline = path[[0,1,corner,throat]]
        stroke = np.diff(outline,axis=0)
        tangent = unit(stroke)
        inward = np.c_[-tangent[:,1],tangent[:,0]]
        inward *= np.sign(np.einsum("ij,ij->i",inward,outline.mean(axis=0)-outline[:-1]))[:,None]
        length = np.linalg.norm(stroke,axis=1)
        corrected = pixels.copy()
        for _ in range(2):
            for i,(start,direction,normal) in enumerate(zip(outline[:-1],tangent,inward)):
                delta = corrected-start
                along = delta@direction/length[i]
                start_scope = (.56,-.08,-.08)[i]
                stop_scope = (1.08,1.08,.83)[i]
                parameter = np.minimum(1.,np.minimum((along-start_scope)*9.,(stop_scope-along)*9.))
                change = np.maximum(0.,-(delta@normal))*np.maximum(0.,parameter)
                corrected += change[:,None]*normal
        # Constrain only the free rim; do not cut a second loop inside the
        # shoulder or detach either bank of its welded seam.
        seam_distance = cKDTree(seam).query(points)[0]
        fade = np.clip((seam_distance-.012)/.028,0.,1.)
        moves = np.linalg.norm(corrected-pixels,axis=1)*fade
        active = moves>.025
        corrected = pixels+(corrected-pixels)*fade[:,None]
        eye,rays = camera_rays(corrected[active],camera,view)
        depth = np.linalg.norm(points[active]-eye,axis=1)
        points[active] = hull.outside(eye+unit(rays)*depth[:,None])
        drafts[name] = points,faces
    return drafts


def profile_lines(masks, depth_paths=None):
    """Read the fore and aft contour of each dressed profile."""
    paths = {} if depth_paths is None else depth_paths
    lines = {}
    for angle in ("090","270"):
        visible = masks[angle]
        rows = np.flatnonzero(visible.any(axis=1))
        columns = np.arange(visible.shape[1])
        left = np.where(visible[rows],columns,visible.shape[1]).min(axis=1)
        right = np.where(visible[rows],columns,-1).max(axis=1)
        for front,edge in ((True,left if angle=="090" else right),
                           (False,right if angle=="090" else left)):
            source = np.c_[rows,gaussian_filter1d(edge.astype(float),2.)+.5]
            known = paths.get(angle,{}).get("front" if front else "rear")
            if known is not None:
                known = np.asarray(known,dtype=float)
                # Long visible strokes take priority over isolated mask pixels
                # near a strap or at the very tip of the drafting silhouette.
                source = known
            lines[angle,front] = source
    return lines


def line_depth(camera, primary, side, pixels, initial, line):
    """Intersect primary drawing rays with the authored side contour."""
    eye,rays = camera_rays(pixels,camera,primary)
    points = initial.copy()
    for _ in range(3):
        profile,_ = project(points,camera,side)
        column = np.interp(profile[:,1],line[:,0],line[:,1])
        points = side_pinned(pixels,column,camera,primary,side)
    return np.einsum("ij,ij->i",points-eye,rays)/np.einsum("ij,ij->i",rays,rays)


def worn_depth(support, points, pixels, camera, view, normal_clearance):
    """Locate the real tunic below the panel along calibrated drawing rays."""
    xy,inv_depth = project(support.vertices,camera,view)
    low = np.floor(pixels.min(axis=0)).astype(int)-2
    high = np.ceil(pixels.max(axis=0)).astype(int)+3
    faces = support.faces
    triangles = xy[faces]
    region = ((triangles.max(axis=1)>low)&(triangles.min(axis=1)<high)).all(axis=1)
    owner,_,_,depth = fill(triangles[region]-low,tuple(high-low),-inv_depth[faces[region]])
    x,y = np.floor(pixels-low).astype(int).T
    eye,ray = camera_rays(pixels,camera,view)
    hits = owner[y,x]>=0
    safe = np.full(len(points),np.inf)
    if hits.any():
        normals = support.face_normals[np.flatnonzero(region)[owner[y[hits],x[hits]]]]
        facing = np.einsum("ij,ij->i",normals,-unit(ray[hits]))
        station = -1./depth[y[hits],x[hits]]
        # Perspective depth is the station along the unnormalised camera ray.
        safe[hits] = station-normal_clearance/np.clip(facing,.38,1.)
    return safe


def fair_depth(points, faces, desired, lower, upper, fixed):
    """Solve for a gentle depth correction with limits on both visible surfaces."""
    edges = np.unique(np.sort(trimesh.geometry.faces_to_edges(faces),axis=1),axis=0)
    length = np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1)
    weight = 1./np.maximum(length,.004)
    a,b = edges.T
    graph = coo_matrix((np.r_[weight,weight],(np.r_[a,b],np.r_[b,a])),
                       shape=(len(points),len(points))).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    laplace = diags(1./np.maximum(1.,degree))@(diags(degree)-graph)
    stiffness = 160.*(laplace.T@laplace)+3.5*(laplace+laplace.T)
    correction = np.zeros(len(points))
    for _ in range(8):
        below = correction<lower
        above = correction>upper
        weight = 1.05+2.8*below+13.*above+160.*fixed
        rhs = 1.05*desired+np.where(below,2.8*lower,0.)+np.where(above,13.*upper,0.)
        correction = spsolve(stiffness+diags(weight),rhs)
    correction[fixed] = 0.
    return correction


def neck_profile_depth(points, faces, camera, primary, pixels, side, trace, corners):
    """Pin the marked inner edge, then dissolve its depth into the front plate."""
    after = dict(_boundary(faces))
    if corners[0] not in after or corners[3] not in after:
        return np.zeros(len(points)),np.zeros(len(points))
    loop = [int(corners[0])]
    while after[loop[-1]]!=loop[0]:
        loop.append(int(after[loop[-1]]))
    throat = loop.index(corners[3])
    inner = loop[throat:]+loop[:1] if corners[1] in loop[:throat] else loop[:throat+1]
    inner = np.asarray(inner)
    assigned = line_depth(camera,primary,side,pixels[inner],points[inner],np.asarray(trace))
    distance,nearest = cKDTree(points[inner]).query(points)
    weight = np.clip(1.-distance/.034,0.,1.)
    return assigned[nearest],weight**2*(3.-2.*weight)


def profile_envelope(points, camera, lines, allowance=.008):
    """Limit physical depth on both sides, including the shared shoulder weld."""
    near = np.full(len(points),np.inf)
    far = np.full(len(points),-np.inf)
    for angle in ("090","270"):
        view = camera["views"][angle]
        eye,right,_,depth = camera_axes(camera,view)
        pixels,_ = project(points,camera,view)
        for front in (True,False):
            curve = lines[angle,front]
            x = np.interp(pixels[:,1],curve[:,0],curve[:,1])
            slope = (x-view["axis_column"])/view["focal_pixels"]
            plane = right-slope[:,None]*depth
            forward = points[:,2]-np.einsum("ij,ij->i",plane,points-eye)/plane[:,2]
            if front:
                near = np.minimum(near,forward+allowance)
            else:
                far = np.maximum(far,forward-allowance)
    # The foremost authored edge leads when a cropped rear view disagrees.
    return np.clip(points[:,2],np.minimum(far,near),near)


def keep_open_neck(points, supports, view, clearance):
    """Keep the plate outside actual neck tissue, leaving the collar in front."""
    result = points.copy()
    sign = 1. if np.cos(np.deg2rad(view["turn"]))>0. else -1.
    for mesh in supports:
        nearest,_,faces = closest_support(mesh,result)
        normals = mesh.face_normals[faces]
        gap = np.einsum("ij,ij->i",result-nearest,normals)
        facing = sign*normals[:,2]
        needs = (gap<clearance)&(facing>.22)
        result[needs,2] += sign*np.minimum(.022,(clearance-gap[needs])/facing[needs])
    return result


def fit_profile_panels(drafts, camera, masks, seams, supports, depth_paths=None, *, strict=False, corners=None):
    """Shape the primary outlines against drawn side lines and the worn tunic."""
    lines = profile_lines(masks,depth_paths)
    all_seams = np.vstack(seams)
    clearances = {}
    neck = np.array([line[0] for line in seams])
    neck_width = abs(neck[:,0]).max()+.060
    neck_floor = neck[:,1].min()-.055
    for name,(points,faces) in drafts.items():
        front = name!="Rear"
        view = camera["views"]["000" if front else "180"]
        pixels,_ = project(points,camera,view)
        eye,rays = camera_rays(pixels,camera,view)
        original = np.einsum("ij,ij->i",points-eye,rays)/np.einsum("ij,ij->i",rays,rays)
        stations = []
        for angle in ("090","270"):
            stations.append(line_depth(camera,view,camera["views"][angle],pixels,points,lines[angle,front]))
        blend = np.clip(.5+points[:,0]/.13,0.,1.)
        outline = np.maximum(*stations) if strict else blend*stations[0]+(1.-blend)*stations[1]
        depth_limit = outline-original
        depth_limit = np.clip(depth_limit,-.105,.105)
        # Do not pull an already sheltered station forward to a silhouette
        # belonging to a different lateral section of the same profile.
        wanted = np.clip(depth_limit-.004,0.,.095)
        clearance = .009 if strict else .006
        worn_limits = [worn_depth(mesh,points,pixels,camera,view,clearance) for mesh in supports]
        safe = np.minimum.reduce(worn_limits)-original
        open_neck = (abs(points[:,0])<neck_width)&(points[:,1]>neck_floor)
        if strict:
            safe[open_neck] = np.inf
        upper = np.clip(safe,-.018,.100)
        seam_distance = cKDTree(all_seams).query(points)[0]
        fixed = seam_distance<.005
        clearance_limit = depth_limit-.012
        correction = fair_depth(points,faces,wanted,clearance_limit,upper,fixed)
        if strict:
            # Keep the canonical shoulder weld. The neckline on either side
            # follows the slant of the traced drawing in the profile camera.
            exact = np.minimum(np.maximum(correction,clearance_limit),upper)
            angle = "090" if name=="Front left" else "270"
            trace = (depth_paths or {}).get(angle,{}).get("neck")
            if front and trace is not None:
                neck_station,weight = neck_profile_depth(
                    points,faces,camera,view,pixels,camera["views"][angle],trace,corners[name])
                neck_target = np.minimum(np.maximum(neck_station-original,clearance_limit),upper)
                exact += weight*(neck_target-exact)
            away = np.clip((seam_distance-.005)/.019,0.,1.)
            correction += away**2*(3.-2.*away)*(exact-correction)
        station = original+correction
        moved = points.copy()
        active = abs(correction)>1.e-9
        moved[active] = eye+station[active,None]*rays[active]
        if strict:
            envelope = profile_envelope(moved,camera,lines)
            actual_pixels,_ = project(moved,camera,view)
            actual_eye,actual_rays = camera_rays(actual_pixels,camera,view)
            support = np.minimum.reduce([
                worn_depth(mesh,moved,actual_pixels,camera,view,clearance) for mesh in supports
            ])
            limit = actual_eye[2]+support*actual_rays[:,2]
            active = np.isfinite(limit)&~fixed&~open_neck
            moved[active,2] = (np.maximum(envelope,limit) if front else np.minimum(envelope,limit))[active]
            neck_move = open_neck&~fixed
            moved[neck_move,2] = envelope[neck_move]
            if neck_move.any():
                moved[neck_move] = keep_open_neck(moved[neck_move],supports,view,.006)
        drafts[name] = moved,faces
        adjusted = np.linalg.norm(moved-points,axis=1)
        clearances[name] = {
            "maximum_surface_displacement_mm":round(1000.*float(adjusted.max(initial=0.)),2),
            "incompatible_samples":int(np.count_nonzero((upper<clearance_limit)&~fixed)),
            "maximum_conflict_mm":round(1000.*float(np.maximum(0.,clearance_limit[~fixed]-upper[~fixed]).max()),2),
            "minimum_adjustment_mm":round(1000.*float(correction.min()),2),
            "maximum_adjustment_mm":round(1000.*float(correction.max()),2),
        }
    return drafts,clearances

def conform_profile(drafts, camera, masks, paths):
    """Refine the silhouette before limiting it to the drawn side edges."""
    limits = profile_lines(masks,paths)
    refined = {}
    for name,(points,faces) in drafts.items():
        # Keep the original corner indices. Shared edge midpoints are generated
        # in both panels, then constrained with the same spatial envelope.
        points,faces = trimesh.remesh.subdivide(points,faces)
        for _ in range(3):
            points[:,2] = profile_envelope(points,camera,limits,allowance=.005)
        refined[name] = points,faces
    return refined


def fair_plate_details(shell):
    """Remove shallow front ripples and side-edge nicks without resizing the plate."""
    points = shell.metadata["plate_inner"]
    faces = shell.metadata["plate_outer"]
    rim = shell.metadata["mantle_rim_edges"]
    count = len(points)
    shading_normals = shell.vertex_normals.copy()
    normals = shading_normals[:count]
    a,b = rim.T
    pairs = np.unique(np.sort(trimesh.geometry.faces_to_edges(faces),axis=1),axis=0)
    first,last = np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]]
    degree = np.bincount(first,minlength=count)
    move = np.zeros_like(points)
    interior = np.ones(count,bool)
    interior[a] = False
    front_count = sum(count for name,count in shell.metadata["panel_faces"].items()
                      if name.startswith("Front"))
    front = np.zeros(count,bool)
    front[np.unique(faces[:front_count])] = True
    seam = np.vstack(list(shell.metadata["shoulder_seams"].values()))
    away = cKDTree(seam).query(points)[0]
    work = interior&front&(away>.012)
    for _ in range(4):
        adjusted = points+move
        total = np.column_stack([np.bincount(first,weights=adjusted[last,k],minlength=count)
                                 for k in range(3)])
        mean = total/np.maximum(degree,1)[:,None]
        normal_delta = np.einsum("ij,ij->i",mean-adjusted,normals)
        current = np.einsum("ij,ij->i",move,normals)
        current[work] = np.clip(current[work]+.40*normal_delta[work],-.0010,.0010)
        move[work] = normals[work]*current[work,None]
    before = np.zeros(count,dtype=int)
    before[b] = a
    previous = points[before[a]]-points[a]
    following = points[b]-points[a]
    # Keep angular corners and only fair a small, almost collinear side nick.
    gentle = np.einsum("ij,ij->i",unit(previous),unit(following))<-.62
    flank = abs(normals[a,0])>.50
    delta = .30*(previous+following)*.5
    amount = np.linalg.norm(delta,axis=1)
    delta *= np.minimum(1.,.0013/np.maximum(amount,1.e-9))[:,None]
    move[a[gentle&flank]] = delta[gentle&flank]
    # Fair across the ridge from both sides of the *same* closed hem.
    after = np.zeros(count,dtype=int)
    after[a] = b
    near = cKDTree(np.vstack([line[-1] for line in shell.metadata["shoulder_seams"].values()])).query(points[a])[0]
    for index in np.flatnonzero(near<.020):
        vertex = a[index]
        neighbors = []
        for links in (before,after):
            steps = [vertex]
            length = [0.]
            while length[-1]<.009:
                other = links[steps[-1]]
                length.append(length[-1]+np.linalg.norm(points[other]-points[steps[-1]]))
                steps.append(other)
            fraction = (.009-length[-2])/(length[-1]-length[-2])
            neighbors.append(points[steps[-2]]+(points[steps[-1]]-points[steps[-2]])*fraction)
        offset = .58*(np.mean(neighbors,axis=0)-points[vertex])
        weight = 1.-near[index]/.020
        move[vertex] = weight*offset*min(1.,.0022/max(1.e-9,np.linalg.norm(offset)))
    shell.vertices = np.asarray(shell.vertices)+np.vstack((move,move,move[a]))
    shell.vertex_normals = shading_normals
    shell.metadata["plate_inner"] = points+move
    shell.metadata["mantle_lining"] = shell.metadata["plate_inner"]
    return float(np.linalg.norm(move,axis=1).max()*1000)


def fair_drawn_rim(shell):
    """Fit the cut as smooth arcs between the authored corners."""
    points = shell.metadata["plate_inner"]
    edges = shell.metadata["mantle_rim_edges"]
    after = dict(edges)
    loop = [int(edges[0,0])]
    while after[loop[-1]]!=loop[0]:
        loop.append(after[loop[-1]])
    controls = np.unique(np.concatenate(list(shell.metadata["panel_corners"].values())))
    fixed = np.flatnonzero(np.isin(loop,controls))
    move = np.zeros_like(points)
    for start,stop in zip(fixed,np.r_[fixed[1:],fixed[:1]+len(loop)]):
        ids = np.asarray(loop)[np.arange(start,stop+1)%len(loop)]
        arc = points[ids]
        distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(arc,axis=0),axis=1))]
        if len(ids)<5 or distance[-1]<.013 or (np.diff(distance)<=1.e-8).any():
            continue
        spacing = np.linspace(0.,distance[-1],max(3,round(distance[-1]/.015)+1))
        blurred = gaussian_filter1d(CubicSpline(distance,arc)(spacing),.65,axis=0,mode="nearest")
        blurred[[0,-1]] = arc[[0,-1]]
        delta = CubicSpline(spacing,blurred,bc_type="natural")(distance)-arc
        amount = np.linalg.norm(delta,axis=1)
        move[ids] = delta*np.minimum(1.,.0024/np.maximum(1.e-9,amount))[:,None]
    near,neighbor = cKDTree(points[loop]).query(points)
    interior = (near<.012)&~np.isin(np.arange(len(points)),loop)
    move[interior] = move[np.asarray(loop)[neighbor[interior]]]*(1.-near[interior]/.012)[:,None]**2
    shell.vertices = np.asarray(shell.vertices)+np.vstack((move,move,move[edges[:,0]]))
    shell.metadata["plate_inner"] = points+move
    shell.metadata["mantle_lining"] = shell.metadata["plate_inner"]
    return float(np.linalg.norm(move,axis=1).max(initial=0.)*1000.)


def rendered_profile_steps(points, faces, camera, lines, groups, count):
    """Bound the interpolated triangle edges, including between fit vertices."""
    along_front = np.zeros(count)
    along_back = np.zeros(count)
    size = camera.get("image_size",camera.get("picture_size"))
    for angle in ("090","270"):
        view = camera["views"][angle]
        xy,z = project(points,camera,view)
        hit,_,_,depth = fill(xy[faces],size,-z[faces])
        for front in (True,False):
            line = lines[angle,front]
            left = (angle=="090")==front
            rows = np.arange(max(0,int(np.ceil(line[0,0]))),min(size[1],int(line[-1,0])+1))
            active = hit[rows]>=0
            cols = np.arange(size[0])
            bound = (np.where(active,cols,size[0]).min(axis=1) if left else
                     np.where(active,cols,-1).max(axis=1))
            inside = (bound>=0)&(bound<size[0])
            rows,bound = rows[inside],bound[inside]
            wanted = np.interp(rows+.5,line[:,0],line[:,1])
            distance = (wanted-bound-.5 if left else bound+.5-wanted)
            excess = np.clip(distance/(-depth[rows,bound]*view["focal_pixels"])-.006,0.,.022)
            ids = groups[faces[hit[rows,bound]]]
            np.maximum.at(along_front if front else along_back,ids.ravel(),np.repeat(excess,3))
    return np.where(along_front>0.,-along_front,along_back)


def finish_profile(shell, camera, masks, paths):
    """Restore the authored side limit after the rolled rim is assembled."""
    lines = profile_lines(masks,paths)
    for angle in ("090","270"):
        path = lines[angle,True]
        y = np.arange(path[0,0],path[-1,0]+1.)
        straight = np.interp(y,path[:,0],path[:,1])
        above = np.interp(y-5.,path[:,0],path[:,1])
        below = np.interp(y+5.,path[:,0],path[:,1])
        steep = np.clip((abs(above-below)-8.)/16.,0.,1.)
        sheltered = np.maximum.reduce([above,straight,below]) if angle=="090" else np.minimum.reduce([above,straight,below])
        lines[angle,True] = np.c_[y,straight+steep*(sheltered-straight)]
    count = len(shell.metadata["plate_inner"])
    rim = shell.metadata["mantle_rim_edges"][:,0]
    groups = np.r_[np.arange(count),np.arange(count),rim]
    made = shell.vertices.copy()
    for _ in range(3):
        steps = profile_envelope(made,camera,lines,allowance=.003)-made[:,2]
        inward = np.zeros(count)
        outward = np.zeros(count)
        np.minimum.at(inward,groups,steps)
        np.maximum.at(outward,groups,steps)
        move = np.where(inward<0.,inward,outward)
        made[:,2] += move[groups]
    for _ in range(4):
        move = rendered_profile_steps(made,shell.faces,camera,lines,groups,count)
        if abs(move).max(initial=0.)<.0004:
            break
        made[:,2] += move[groups]
    shell.vertices = made
    shell.metadata["plate_inner"] = made[count:2*count]
    shell.metadata["mantle_lining"] = shell.metadata["plate_inner"]
    outer = trimesh.Trimesh(made[:count],shell.metadata["plate_outer"],process=False)
    normals = outer.vertex_normals
    a,b = shell.metadata["mantle_rim_edges"].T
    side = unit(np.cross(made[b]-made[a],normals[a]))
    shell.vertex_normals = np.vstack((normals,-normals,side))
    return shell


def shoulder_plates(camera, masks, drawings, supports, *, thickness=.005, clearance=.004, depth_masks=None, depth_paths=None, depth_support=None, depth_body=None, strict_profile=False, profile_first=False):
    """Fit drawn front and rear plates with a shared shoulder seam."""
    if not {"000","090","180","270"}<=masks.keys():
        raise ValueError("Stiff plates need front, rear and both profile drawings")
    fore,back = camera["views"]["000"],camera["views"]["180"]
    hull = ShoulderHull(supports,camera,masks,clearance)
    fronts,backs,seams,fringes = [],[],[],[]
    for sign,angle in ((1,"090"),(-1,"270")):
        profile = camera["views"][angle]
        front_tip,crown,back_tip = side_landmarks(masks[angle],drawings.get(angle),sign==1)
        front,outer_front = panel_contour(masks["000"],fore["axis_column"],sign)
        rear,outer_rear = panel_contour(masks["180"],back["axis_column"],-sign,joined=True)
        seam = shoulder_seam(front,crown,profile,camera,fore,hull)
        fronts.append(front)
        backs.append(rear)
        seams.append(seam)
        fringes.append((outer_front,outer_rear,profile,masks[angle],crown,front_tip,back_tip))

    rear = rear_outline(backs,back["axis_column"])
    throat_indices = [int(np.argmin(abs(path[:,0]-fore["axis_column"]))) for path in fronts]
    eye,rays = camera_rays([path[index] for path,index in zip(fronts,throat_indices)],camera,fore)
    throat_points = hull.rays(eye,unit(rays))
    throat_depth = float(np.linalg.norm(throat_points-eye,axis=1).min())
    rear_seams,rear_guides = [],[]
    specifications = []
    authored_corners = {}
    rear_controls = []
    for index,(front,path,seam,fringe) in enumerate(zip(fronts,backs,seams,fringes)):
        outer_front,outer_rear,profile,mask,crown,front_tip,back_tip = fringe
        i,j,k = [int(np.argmin(np.linalg.norm(rear-point,axis=1)))
                 for point in path[[0,1,outer_rear]]]
        rear_seams.append((i,j,seam))
        front_key,rear_key = ("045","135") if index==0 else ("315","225")
        front_hint = oblique_hint(camera,drawings,front_key)
        rear_hint = oblique_hint(camera,drawings,rear_key)
        rear_guides.append((j,k,profile,mask,(crown,back_tip),rear_hint))
        side = "left" if index==0 else "right"
        front_guides = [(1,outer_front,profile,mask,(crown,front_tip),front_hint)]
        throat = (throat_indices[index],throat_depth)
        name = f"Front {side}"
        specifications.append((name,front,[(0,1,seam)],front_guides,fore,throat))
        authored_corners[name] = [0,1,outer_front,throat_indices[index]]
        rear_controls.append((i,j,k))
    specifications.append(("Rear",rear,rear_seams,rear_guides,back,None))
    # Both rear outer edges, plus the upper and lower center of the outline.
    center = np.flatnonzero(np.isclose(rear[:,0],back["axis_column"]))
    center = center[np.argsort(rear[center,1])]
    authored_corners["Rear"] = [*rear_controls[0],*rear_controls[1],center[0],center[-1]]
    drafts,reports,corner_indices = {},{},{}
    for name,path,seam_lines,edge_guides,view,throat in specifications:
        points,faces,authored = plate_surface(path,seam_lines,edge_guides,camera,view,hull,throat=throat)
        drafts[name] = points,faces
        corner_indices[name] = authored[authored_corners[name]]
    corners = [fringe[0] for fringe in fringes]
    drafts = drawn_front_cut(camera,fore,fronts,corners,throat_indices,seams,drafts,hull)
    profile_fit = {}
    if depth_masks is not None or depth_paths is not None:
        worn = [supports[0] if depth_support is None else depth_support]
        if strict_profile and depth_body is not None:
            worn.append(depth_body)
        drafts,profile_fit = fit_profile_panels(
            drafts,camera,masks if depth_masks is None else depth_masks,seams,
            worn,depth_paths,strict=strict_profile and not profile_first,corners=corner_indices)
        if profile_first:
            drafts = conform_profile(drafts,camera,masks if depth_masks is None else depth_masks,depth_paths)
    for name,(points,faces) in drafts.items():
        reports[name] = lining_gaps(points,faces,supports,hull)
    mesh = close_assembled_plates(drafts,hull,thickness)
    mesh.metadata["shoulder_seams"] = dict(zip(("090","270"),seams))
    index = cKDTree(mesh.metadata["plate_inner"])
    mesh.metadata["panel_corners"] = {
        name:index.query(drafts[name][0][ids])[1] for name,ids in corner_indices.items()
    }
    fairing_mm = fair_plate_details(mesh)
    rim_fairing = 0.
    if profile_first:
        finish_profile(mesh,camera,masks if depth_masks is None else depth_masks,depth_paths)
        rim_fairing = fair_drawn_rim(mesh)
        mesh.metadata["even_raised_rim"] = True
        mesh.metadata["profile_limits"] = profile_lines(masks if depth_masks is None else depth_masks,depth_paths)
    return {"Mantle":mesh},{"panels":reports,"profile_fit":profile_fit,"maximum_fairing_mm":round(fairing_mm,3),"rim_fairing_mm":round(rim_fairing,3),
                           "sample_count":sum(row["sample_count"] for row in reports.values()),
                           "minimum_lining_gap_mm":min(row["minimum_lining_gap_mm"] for row in reports.values()),
                           "lining_samples_below_margin":sum(row["lining_samples_below_margin"] for row in reports.values()),
                           "minimum_convex_clearance_bound_mm":min(row["minimum_convex_clearance_bound_mm"] for row in reports.values()),
                           "uncertified_lining_samples":sum(row["uncertified_lining_samples"] for row in reports.values())}
