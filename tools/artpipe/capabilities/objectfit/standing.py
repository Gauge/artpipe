"""Fit one symmetric standing stance without changing the rig's bind pose."""
import numpy as np
from scipy.spatial.transform import Rotation

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill


def toe_out(boots, joints, camera, outlines):
    """Compare the foot region below the ankle, excluding the shafts."""
    def overlap(view, mask, angle):
        feet = np.array([joints[s+"Foot"] for s in boots])
        height = np.mean([np.linalg.norm(joints[s+"LowerLeg"]-joints[s+"Foot"]) for s in boots])
        row = int(project(feet+[0,.12*height,0],camera,view)[0][:,1].mean())
        if not 0 <= row < len(mask) or not mask[row:].any():
            raise ValueError("No drawn boot outline below the ankle")
        target = mask[row:]
        actual = np.zeros_like(target,dtype=bool)
        for side,(vertices, faces) in boots.items():
            hip = joints[side+"UpperLeg"]
            yaw = angle if side=="left" else -angle
            points = Rotation.from_euler("y",yaw,degrees=True).apply(vertices-hip)+hip
            uv,z = project(points,camera,view)
            uv[:,1] -= row
            actual |= fill(uv[faces],target.shape[::-1],-z[faces])[0]>=0
        return float((actual&target).sum()/(actual|target).sum())

    if set(boots)!={"left","right"}:
        raise ValueError("Standing stance needs both boots")
    def scores(angle):
        return {a:overlap(camera["views"][a],outlines[a],angle) for a in outlines if a in camera["views"]}

    measured = {n:scores(n) for n in range(0,46,3)}
    def best():
        return max(measured,key=lambda n:(sum(measured[n].values()),-n))

    coarse = best()
    for n in range(max(0,coarse-2),min(45,coarse+2)+1):
        if n not in measured:
            measured[n] = scores(n)
    angle = best()
    return dict(degrees=angle,bind=measured[0],standing=measured[angle])


def add_standing(rig, degrees):
    """Add constant local rotations for the two thigh joints to a GLB File."""
    nodes = rig.doc["nodes"]
    names = {node.get("name"):i for i,node in enumerate(nodes)}
    parents = {child:i for i,node in enumerate(nodes) for child in node.get("children",[])}
    def basis(i):
        node = nodes[i]
        if "matrix" in node:
            return Rotation.from_matrix(np.reshape(node["matrix"],(4,4)).T[:3,:3])
        return Rotation.from_quat(node.get("rotation",[0,0,0,1]))

    clip = dict(name="standing",samplers=[],channels=[])
    clips = rig.doc.setdefault("animations",[])
    if any(a.get("name")=="standing" for a in clips):
        raise ValueError("Rig already contains a standing clip")
    time = rig.add(np.array([[0.],[1.]],dtype=np.float32),target=None,bounds=True)
    for side,yaw in (("left",degrees),("right",-degrees)):
        joint = names[side+"UpperLeg"]
        if "matrix" in nodes[joint]:
            raise ValueError("Animated thigh joints require TRS nodes")
        parent = Rotation.identity()
        i = joint
        while i in parents:
            i = parents[i]
            parent = basis(i)*parent
        local = parent.inv()*Rotation.from_euler("y",yaw,degrees=True)*parent*basis(joint)
        values = np.tile(local.as_quat(),(2,1)).astype(np.float32)
        clip["channels"].append(dict(sampler=len(clip["samplers"]),target=dict(node=joint,path="rotation")))
        clip["samplers"].append(dict(input=time,output=rig.add(values,target=None),interpolation="STEP"))
    from .standing_cloth import KEY
    for index,node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh = rig.doc["meshes"][node["mesh"]]
        targets = mesh.get("extras",{}).get("targetNames",[])
        if KEY not in targets:
            continue
        weights = np.array(node.get("weights",mesh.get("weights",[0.]*len(targets))),dtype=np.float32)
        weights[targets.index(KEY)] = 1.
        values = np.tile(weights,2).reshape(-1,1)
        clip["channels"].append(dict(sampler=len(clip["samplers"]),target=dict(node=index,path="weights")))
        clip["samplers"].append(dict(input=time,output=rig.add(values,target=None),interpolation="STEP"))
    clips.append(clip)


def measure(rows, results, baked, joints, camera, sheet):
    """Use a calibrated complete pair only. A missing view leaves neutral turns."""
    from PIL import Image

    if not {"leftFoot", "rightFoot"} <= joints.keys():
        return None
    for row in rows:
        if row["kind"]!="foot":
            continue
        pieces = results.get(row["name"],{}).get("pieces",[])
        boots = {}
        for key in pieces:
            if key in baked:
                mesh = baked[key]
                side = min(("left", "right"), key=lambda s: abs(
                    np.median(mesh.vertices[:, 0]) - joints[s+"Foot"][0]))
                boots[side] = (mesh.vertices, mesh.faces)
        if len(boots)!=2:
            continue
        outlines = {}
        for angle in tuple(f"{a:03}" for a in range(0,360,45)):
            path = sheet/f"cut_{angle}.png"
            if angle in camera["views"] and path.is_file():
                with Image.open(path) as image:
                    if "A" in image.getbands() and image.size==tuple(camera["image_size"]):
                        outlines[angle] = np.asarray(image.getchannel("A"))>127
        if len(outlines) >= 2:
            return toe_out(boots,joints,camera,outlines)
    return None
