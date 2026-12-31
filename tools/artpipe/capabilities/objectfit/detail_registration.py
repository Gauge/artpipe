"""Register the drawn artwork of raised details before copying it to a fitted UV atlas."""
import numpy as np
from capabilities.garmentextract.projection import project


def supported_offsets(offsets, width):
    """A local match needs majority explained contrast, or corroboration."""
    # Normalised positive correlation squared is the fraction of contrast
    # explained by the affine intensity fit. A lone ambiguous ridge must
    # not replace the baked drawing over a whole neighbourhood.
    reliable = [(x,y) for *_,x,y,score in offsets if score >= np.sqrt(.5)]
    return [r for r in offsets if any(np.hypot(r[-3]-x,r[-2]-y)<=.02*width
                                      for x,y in reliable)]


def paint_front(mesh,camera,drawing):
    """Register drawn details to the fitted surface relief."""
    from scipy import ndimage
    from PIL import Image
    from capabilities.retexture.raster import fill

    material = getattr(mesh.visual,"material",None)
    atlas = getattr(material,"baseColorTexture",None)
    if atlas is None or mesh.visual.uv is None or not hasattr(material,"to_color"):
        return {"status":"not measured"}
    uv,depth = project(mesh.vertices,camera,camera["views"]["000"])
    ids,bary,_,_ = fill(uv[mesh.faces],camera["image_size"],-depth[mesh.faces])
    solid = ids>=0
    py,px = np.where(solid)
    if len(py)<100:
        return {"status":"not measured"}
    triangles = mesh.faces[ids[solid]]
    z = np.zeros_like(ids,dtype=float)
    z[solid] = (mesh.vertices[triangles,2]*bary[solid]).sum(axis=1)
    width = np.ptp(px)
    # Segment raised features from the broad panel beneath them.
    sigma = width*.03
    smooth = ndimage.gaussian_filter(z,sigma)/np.maximum(.001,ndimage.gaussian_filter(solid.astype(float),sigma))
    raised = solid & (z-smooth>.006)
    groups,n = ndimage.label(raised)
    sizes = np.bincount(groups.ravel(),minlength=n+1)
    if n==0 or sizes[1:].max()<30:
        return {"status":"not measured"}
    # Search for the matching ink on the registered front. Normalised
    # correlation of the broad strokes ignores the previous thin double rim.
    import cv2 as cv
    visible = np.zeros_like(z,dtype=np.float32)
    texels = (mesh.visual.uv[triangles]*bary[solid,:,None]).sum(axis=1)
    visible[solid] = material.to_color(texels)[:,:3].mean(axis=1)
    ref = drawing[:,:,:3].mean(axis=2).astype(np.float32)
    def contrast(image):
        return cv.GaussianBlur(image,(0,0),2)-cv.GaussianBlur(image,(0,0),10)
    template,reference = contrast(visible),contrast(ref)
    margin = max(3, int(.1*width))
    offsets = []
    for index,(ys,xs) in enumerate(ndimage.find_objects(groups),1):
        if sizes[index]<30 or max(xs.stop-xs.start,ys.stop-ys.start)<12:
            continue
        top,bottom = max(margin,ys.start-8),min(len(z)-margin,ys.stop+7)
        left,right = max(margin,xs.start-8),min(z.shape[1]-margin,xs.stop+7)
        if top>=bottom or left>=right:
            continue
        patch = template[top:bottom,left:right]
        search = reference[top-margin:bottom+margin,left-margin:right+margin]
        if np.std(patch)<2:
            continue
        score = cv.matchTemplate(search,patch,cv.TM_CCOEFF_NORMED)
        dy,dx = np.array(np.unravel_index(score.argmax(),score.shape))-margin
        if score.max()<.50 or max(abs(dy),abs(dx))>=margin:
            continue
        offsets.append((int(sizes[index]),top,bottom,left,right,int(dx),int(dy),float(score.max())))
    candidates = len(offsets)
    offsets = supported_offsets(offsets,width)
    if not offsets:
        return {"status":"unconfirmed relief" if candidates else "not measured",
                "rejected":candidates}
    offsets.sort(reverse=True)
    # Invert the UV map once. Continue the front around small ridges and
    # preserve the original side panels, rear lining and UV seams.
    if max(atlas.size)<2048:
        atlas = atlas.resize(tuple(2*s for s in atlas.size),Image.Resampling.BICUBIC)
    tex = np.array(atlas.convert("RGB"))
    chart = (mesh.visual.uv*[1,-1]+[0,1])*atlas.size
    faces,b,_ = fill(chart[mesh.faces],atlas.size)
    valid = faces>=0
    tri = mesh.faces[faces[valid]]
    points = (mesh.vertices[tri]*b[valid,:,None]).sum(axis=1)
    sample,_ = project(points,camera,camera["views"]["000"])
    col,row = sample.T
    v = np.clip(row.astype(int),0,len(z)-1)
    u = np.clip(col.astype(int),0,z.shape[1]-1)
    weight = np.zeros(len(v))
    shift = np.zeros((2,len(v)))
    for _,top,bottom,left,right,dx,dy,_score in offsets:
        distance = np.maximum(0.,np.maximum(top-row,row-bottom))
        distance = np.maximum(distance,np.maximum(left-col,col-right)-.18*width)
        alpha = (1.-weight)*np.clip(1.-distance/(.16*width),0,1)
        shift += np.array([[dy],[dx]])*alpha
        weight += alpha
    shift /= np.maximum(weight,1.e-8)
    weight *= np.clip((points[:,2]-z[v,u]+.067)/.018,0,1)*solid[v,u]
    coords = row+shift[0]-.5,col+shift[1]-.5
    weight *= np.clip(ndimage.map_coordinates(ndimage.distance_transform_edt(drawing[:,:,3]>127),coords,order=1)/6.,0,1)
    colors = np.column_stack([ndimage.map_coordinates(channel,coords,order=1) for channel in drawing[:,:,:3].transpose(2,0,1)])
    tex[valid] = np.rint(weight[:,None]*colors+(1.-weight[:,None])*tex[valid])
    nearest = ndimage.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    material.baseColorTexture = Image.fromarray(tex[tuple(nearest)])
    return dict(rejected=candidates-len(offsets),details=[dict(translation_px=[dx,dy],correlation=round(score,4),box=[left,top,right,bottom])
                         for _,top,bottom,left,right,dx,dy,score in offsets],pixels=int((weight>0).sum()))
