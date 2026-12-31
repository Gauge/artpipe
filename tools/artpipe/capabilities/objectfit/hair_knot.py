"""Fit a rounded knot to registered silhouettes without stretching a rail."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from capabilities.garmentextract.projection import project


def outline_polygons(data, camera):
    """Rasterize portable, calibrated outline annotations from the layer data."""
    masks = {}
    if not isinstance(data,dict):
        raise ValueError("Outline polygons must be keyed by calibrated view")
    for angle,points in data.items():
        p = np.asarray(points,dtype=float)
        size = tuple(camera["image_size"])
        if (angle not in camera["views"] or p.ndim!=2 or p.shape[1]!=2 or len(p)<3
                or not np.isfinite(p).all() or (p<0).any() or (p>=size).any()):
            raise ValueError(f"{angle}: an outline needs at least three in-frame points")
        image = Image.new("1",size)
        ImageDraw.Draw(image).polygon([tuple(point) for point in p],fill=1)
        masks[angle] = np.asarray(image)
    return masks


def rounded_knot(rail, radius, masks, camera, wound=False, crown_top=None):
    """Fit silhouette support in the two profiles and the rear drawing."""
    views = {angle:mask for angle,mask in masks.items() if angle in {"090","180","270"}}
    if len(views)!=3:
        raise ValueError("A measured knot needs left, rear and right outlines")
    mesh = trimesh.creation.icosphere(subdivisions=4)
    local = np.asarray(mesh.vertices).copy()
    azimuth = np.arctan2(local[:,2],local[:,0])
    axis = np.array([0.,.88,.475]) if wound else np.array([0.,1.,0.])
    height = (local@axis+1.)*.5
    if wound:
        groove = .5+.5*np.cos(3.*np.pi*height*2.-azimuth+.26*np.sin(azimuth))
        relief = .105
    else:
        # Two broad fold lines meet the base of a softly flattened knot.
        groove = 1.-.48*np.exp(-((np.sin(azimuth+.28*local[:,1]))/.19)**2)
        relief = .047
    fullness = 1.+relief*(groove-.57)*(1.-.55*local[:,1]**2)
    template = local*fullness[:,None]
    angular = np.linspace(0.,2.*np.pi,40,endpoint=False)
    axes = np.column_stack((np.cos(angular),np.sin(angular)))
    observations = []
    for angle,mask in views.items():
        y,x = np.where(mask)
        outline = np.column_stack((x+.5,y+.5))
        observations.append((camera["views"][angle],(outline@axes.T).max(axis=0)))
    center = np.average(rail,axis=0,weights=np.maximum(radius.max(axis=1),.002)**2)
    extent = float(np.clip(np.quantile(radius,.82),.015,.153))
    start = np.r_[center,np.full(3,np.log(extent)),np.zeros(2)]
    samples = template[::3]

    def place(parameters, points):
        # A side and a rear silhouette do not determine horizontal shear.
        # Fix yaw so they cannot produce a thin, diagonal paddle.
        basis = Rotation.from_rotvec([parameters[6],0.,parameters[7]]).as_matrix()
        return parameters[:3]+(points*np.exp(parameters[3:6]))@basis.T

    def error(parameters):
        world = place(parameters,samples)
        residuals = []
        for view,bounds in observations:
            uv,_ = project(world,camera,view)
            residuals.extend((uv@axes.T).max(axis=0)-bounds)
        # Opposite drawings can disagree slightly on size and tilt. Keep
        # the axes well-conditioned without letting the front set the height.
        roundness = parameters[3:6]-parameters[3:6].mean()
        return np.r_[residuals,4.*parameters[6:],3.*roundness]

    fitted = least_squares(
        error,start,loss="soft_l1",f_scale=2.8,max_nfev=65,
        bounds=(np.r_[center-.22,np.full(3,np.log(.009)),np.full(2,-.35)],
                np.r_[center+.22,np.full(3,np.log(.175)),np.full(2,.35)]))
    vertices = place(fitted.x,template)
    lift = 0.
    if wound and crown_top is not None:
        # A knot behind the scalp still needs a small upper segment above
        # the crown. Seat the intact round body, without stretching it to a
        # front drawing or changing its silhouette ratios.
        want = max(0.,float(crown_top+.245*np.ptp(vertices[:,1])-vertices[:,1].max()))
        # A visible crest must not come at the cost of a new miss in the
        # fitted side views. A step may add at most about two pixels there.
        baseline = np.linalg.norm(error(fitted.x))
        for step in np.linspace(min(.015,want),0.,8):
            seated = fitted.x.copy()
            seated[1] += step
            if np.linalg.norm(error(seated))<=baseline+1.8*np.sqrt(len(observations)):
                lift = float(step)
                break
        vertices[:,1] += lift
    mesh.vertices = vertices
    check = {"fit_views":sorted(views),"center_m":(fitted.x[:3]+[0.,lift,0.]).round(4).tolist(),
             "diameter_mm":(2000.*np.exp(fitted.x[3:6])).round(1).tolist(),
             "relief_percent":round(100.*relief,1),"crown_seating_mm":round(lift*1000.,1)}
    return mesh,height,groove,azimuth,check
