"""Shared rig-weight region labels for fitting and posed collision checks."""

import re
from typing import NamedTuple


NAMES = ("trunk", "left_arm", "right_arm", "left_leg", "right_leg")
REGIONS = (*NAMES, "head", "left_hand", "right_hand")

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_PREFIX = re.compile(r"^(?:mixamorig[0-9]*|j_bip)[_: .-]*",re.I)
_WORDS = re.compile(r"[a-z]+|[0-9]+")


class JointNames(list):
    """Bind-order joint names with a lookup of their parents."""

    def __init__(self, names, parents):
        super().__init__(names)
        self.parents = parents


class JointRegion(NamedTuple):
    kind: str
    side: int
    role: str = ""

    def index(self, *, wrap=False):
        if self.kind=="arm" or (wrap and self.kind=="hand"):
            return self.side
        if self.kind in {"leg","foot"}:
            return self.side+2 if self.side else 0
        if not wrap and self.kind=="hand":
            return self.side+5 if self.side else 0
        return 5 if not wrap and self.kind=="head" else 0


def _named_region(name, ancestor):
    words = _WORDS.findall(_CAMEL.sub(" ",_PREFIX.sub("",name.rsplit("|",1)[-1])).lower())
    terms = set(words)
    side = 1 if terms & {"left","l"} else 2 if terms & {"right","r"} else 0
    side = side or ancestor.side
    if terms & {"head","ear","eye","jaw","tongue","lip","brow","lid"}:
        return JointRegion("head",side)
    if terms & {"thumb","index","middle","ring","little","pinky","finger"}:
        finger = next(word for word in words if word in {"thumb","index","middle","ring","little","pinky","finger"})
        segment = next((word for word in words if word in {"proximal","intermediate","distal"}),"")
        return JointRegion("hand",side,f"{finger}_{segment}" if segment else finger)
    if terms & {"hand","wrist"}:
        return JointRegion("hand",side,"wrist")
    if terms & {"foot","toe","toes","ankle"}:
        return JointRegion("foot",side,"toe" if terms & {"toe","toes"} else "ankle")
    if terms & {"leg","upperleg","lowerleg","thigh","calf","shin","knee"}:
        thigh = bool(terms & {"thigh","upperleg"}) or ("leg" in terms and bool(terms & {"up","upper"}))
        return JointRegion("leg",side,"thigh" if thigh else "shin")
    if terms & {"arm","forearm","upperarm","lowerarm","elbow"}:
        lower = bool(terms & {"forearm","lowerarm","elbow"}) or ("arm" in terms and bool(terms & {"fore","lower"}))
        return JointRegion("arm",side,"forearm" if lower else "upper_arm")
    if terms & {"shoulder","clavicle","collar"}:
        return JointRegion("trunk",side,"collar")
    if terms & {"root","pelvis","hip","hips","spine","chest","neck","torso","waist","trunk"}:
        role = next(word for word in words
                    if word in {"root","pelvis","hip","hips","spine","chest","neck","torso","waist","trunk"})
        return JointRegion("trunk",0,role)
    return ancestor._replace(side=side)


def joint_region(name, parents=None):
    """Classify whole anatomical words and inherit unnamed joints from ancestors."""
    chain = [name]
    lineage = parents or {}
    while lineage.get(chain[-1]) and lineage[chain[-1]] not in chain:
        chain.append(lineage[chain[-1]])
    result = JointRegion("trunk",0)
    for name in reversed(chain):
        result = _named_region(name,result)
    return result


def joint_regions(names):
    """Classifications in skin weight order, compatible with plain name lists."""
    parents = getattr(names,"parents",None)
    return [joint_region(name,parents) for name in names]


def anatomical_joints(points):
    """Use the same anatomical stations on a model rest rig and a VRM rig."""
    names = {"hips":"pelvis", "chest":"spine_03", "spine":"spine_01", "neck":"neck_01"}
    limb = {"UpperArm":"upperarm", "LowerArm":"lowerarm", "Hand":"hand",
            "UpperLeg":"thigh", "LowerLeg":"calf", "Foot":"foot",
            "MiddleDistal":"middle_03", "MiddleProximal":"middle_01"}
    for side, suffix in (("left","l"),("right","r")):
        names.update({side+key:f"{value}_{suffix}" for key,value in limb.items()})
    aliases = {key:points[name] for key,name in names.items() if name in points}
    stations = {"upper_arm":"UpperArm", "forearm":"LowerArm", "wrist":"Hand",
                "thigh":"UpperLeg", "shin":"LowerLeg", "ankle":"Foot",
                "middle_distal":"MiddleDistal", "middle_proximal":"MiddleProximal"}
    trunk = {"pelvis":"hips","hip":"hips","hips":"hips","chest":"chest","spine":"spine","neck":"neck"}
    # Prefer actual joint stations to twist or roll helpers regardless of file order.
    for name in sorted(points,key=lambda n:("twist" in n.lower() or "roll" in n.lower(),len(n))):
        joint = joint_region(name)
        if joint.side and joint.role in stations:
            side = "left" if joint.side==1 else "right"
            aliases.setdefault(side+stations[joint.role],points[name])
        elif joint.kind=="trunk" and joint.role in trunk:
            aliases.setdefault(trunk[joint.role],points[name])
    return {**aliases, **points}


def shoulder_bones(heights, parents, side):
    """Choose the chest and upper arm for a shared rigid shoulder mount."""
    arm_side = {"left":1,"right":2}[side]
    regions = {name:joint_region(name,parents) for name in heights}
    arms = [name for name,region in regions.items() if region==("arm",arm_side,"upper_arm")]
    spines = [name for name,region in regions.items() if region==("trunk",0,"spine")]
    chests = [name for name,region in regions.items() if region==("trunk",0,"chest")]
    arms.sort(key=lambda name:("twist" in name.lower() or "roll" in name.lower(),len(name)))
    if not arms or not (chests or spines):
        raise ValueError(f"A {side} shoulder plate needs an upper-arm joint and a chest or spine joint")
    return max(chests or spines,key=heights.get),arms[0]
