"""Read named rest joints and fit the outboard sleeves of a cloth shell."""
import numpy as np
from scipy.spatial.transform import Rotation


def positions(document):
    nodes=document["nodes"]
    parents={child:parent for parent,node in enumerate(nodes) for child in node.get("children",[])}
    transformed={}

    def matrix(index):
        if index not in transformed:
            node=nodes[index]
            local=np.eye(4)
            if "matrix" in node:
                local=np.asarray(node["matrix"],dtype=float).reshape((4,4)).T
            else:
                local[:3,3]=node.get("translation",[0,0,0])
                local[:3,:3]=Rotation.from_quat(node.get("rotation",[0,0,0,1])).as_matrix()
                local[:3,:3]*=node.get("scale",[1,1,1])
            transformed[index]=matrix(parents[index])@local if index in parents else local
        return transformed[index]
    return {nodes[k].get("name",""):matrix(k)[:3,3] for k in
            {i for skin in document.get("skins",[]) for i in skin["joints"]}}


def pick(points,*names):
    for n in names:
        if n in points:
            return points[n]
    return None


def anatomical_joints(points):
    """Expose the same locations for the mannequin and animation rig joints."""
    joints = dict(points)
    aliases = {
        "hips":("pelvis",), "chest":("spine_03","spine_02","spine"), "neck":("neck_01",),
    }
    limbs = {
        "UpperArm":"upperarm", "LowerArm":"lowerarm", "Hand":"hand",
        "UpperLeg":"thigh", "LowerLeg":"calf", "Foot":"foot",
        "MiddleProximal":"middle_01", "MiddleDistal":"middle_03",
    }
    for side,suffix in (("left","l"),("right","r")):
        aliases.update({side+key:(f"{bone}_{suffix}",) for key,bone in limbs.items()})
    for name, choices in aliases.items():
        value = pick(points,name,*choices)
        if value is not None:
            joints[name] = value
    return joints


def align_sleeves(mesh, joints):
    """Turn softly identified sleeves from their source rail to the rest arms."""
    result=mesh.copy()
    vertices=np.asarray(mesh.vertices).copy()
    center=np.quantile(vertices[:,0],[.01,.99]).mean()
    proof={}
    for side,suffix,word in ((1,"l","left"),(-1,"r","right")):
        shoulder=pick(joints,"upperarm_"+suffix,word+"UpperArm")
        elbow=pick(joints,"lowerarm_"+suffix,word+"LowerArm")
        wrist=pick(joints,"hand_"+suffix,word+"Hand")
        if shoulder is None or elbow is None or wrist is None:
            continue
        arm=wrist-shoulder
        length=np.linalg.norm(arm)
        if length<.15:
            continue
        axis=arm/length
        out=side*(vertices[:,0]-center)
        shoulder_width=side*(shoulder[0]-center)
        width=float(np.quantile(out,.984))
        if width<max(1.55*shoulder_width,.2) or width<.73*side*(wrist[0]-center):
            continue
        # Cuff observations come from the distal, outboard shell, away
        # from open fronts, skirt hems and opposite facing cloth.
        down=(vertices-shoulder)@axis
        edge=out>width*.80
        if edge.sum()<40:
            continue
        distance=np.quantile(down[edge],.86)
        distal=edge&(abs(down-distance)<max(.012,.055*length))
        if distal.sum()<18:
            continue
        source_tip=np.median(vertices[distal],axis=0)
        source=source_tip-shoulder
        extent=np.linalg.norm(source)
        if extent<.13:
            continue
        direction=source/extent
        wanted=wrist-.008*axis
        rotation,_=Rotation.align_vectors(axis[None],direction[None])
        local=vertices-shoulder
        along=local@direction
        sideways=local-along[:,None]*direction
        distance_from_rail=np.linalg.norm(sideways,axis=1)
        spread=np.clip(1-(distance_from_rail-.066)/.074,0.,1.)
        phase=np.clip((along-.047)/.17,0.,1.)
        outboard=np.clip((out-shoulder_width+.006)/.12,0,1)
        weight=phase*spread*outboard
        weight=weight*weight*(3-2*weight)
        turned=rotation.apply(local)+(along/extent)[:,None]*(wanted-shoulder-axis*extent)
        # The elbow is allowed to bend in depth without changing the cuff.
        middle=np.clip(along/extent,0,1)
        portion=np.clip(np.dot(elbow-shoulder,axis)/length,.28,.73)
        elbow_gap=elbow-(shoulder+portion*(wanted-shoulder))
        elbow_blend=np.clip(1-abs(middle-portion)/min(portion,1-portion),0,1)
        turned+=elbow_blend[:,None]*np.clip(elbow_gap,-.06,.06)
        vertices+=weight[:,None]*(turned-local)
        proof[word]={"turn_degrees":round(float(np.rad2deg(rotation.magnitude())),2),
                     "cuff_shift_mm":round(float(np.linalg.norm(source_tip-wanted))*1000,2),
                     "source_cuff":np.round(source_tip,5).tolist(),"target_cuff":np.round(wanted,5).tolist(),
                     "moved_vertices":int((weight>.05).sum())}
    result.vertices=vertices
    return result,proof
