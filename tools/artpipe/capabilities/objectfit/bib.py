"""Register the bib between the shoulder straps without moving the apron waist."""
import numpy as np

from capabilities.garmentextract.projection import project


def register(points, camera, front, waist):
    view = camera["views"]["000"]
    uv, scale = project(points,camera,view)
    width = np.ptp(np.nonzero(front)[1])
    columns = np.flatnonzero(abs(np.arange(front.shape[1])-view["axis_column"])<.10*width)
    strip = front[:,columns]
    seen = strip.any(axis=0)
    central = (abs(uv[:,0]-view["axis_column"])<.10*width)&(points[:,2]>0)
    if not seen.any() or not central.any():
        raise ValueError("Missing central bib edge")
    target = np.median(strip[:,seen].argmax(axis=0))
    top = central & (uv[:,1] <= uv[central,1].min()+3)
    measured = np.median(uv[top,1])
    shift = (measured-target)/np.median(scale[top]*view["focal_pixels"])
    fraction = np.clip((points[:,1]-waist)/max(.01,np.median(points[top,1])-waist),0.,1.)
    lifted = points.copy()
    lifted[:,1] += fraction**2*(3-2*fraction)*shift
    # The shoulder tab extends just beyond the upper edge of the bib.
    fastener = float(np.median(lifted[top,1])+.012)
    return lifted, dict(fastener_y=fastener,target_row=float(target),source_row=float(measured),lift_mm=round(1000*shift,2))


def plate_rim(vertices, faces, fastener):
    """Sample the outline of the retained bib in unrolled torso coordinates."""
    from scipy import ndimage
    from capabilities.retexture.raster import fill

    x,y,z = vertices.T
    chart = np.c_[.24*np.arctan2(x,z),y]
    chart = (chart-chart.min(axis=0))/.002+3
    kept = faces[(y[faces].mean(axis=1)<=fastener)&(z[faces].min(axis=1)>0)]
    if not len(kept):
        raise ValueError("No front surface below the bib fastener")
    dimensions = np.ceil(chart.max(axis=0)+4).astype(int)
    mask = fill(chart[kept],dimensions,np.hypot(x,z)[kept])[0]>=0
    outline = mask & ~ndimage.binary_erosion(mask)
    distance = ndimage.distance_transform_edt(~outline)
    u,v = chart.astype(int).T
    return vertices[(distance[v,u]<=3)&(y<=fastener+.005)&(z>0)]
