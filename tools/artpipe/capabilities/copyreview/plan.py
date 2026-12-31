"""Collection-specific matching options."""
import math

MARKS = ("signatures", "logos", "wordmarks")


def install_options():
    return [{"shortlist": 1}]


def weights(step, locks):
    return [row for row in locks if row["group"] == "qwenembed"] if "shortlist" in step else []


def needs(step):
    if "shortlist" in step:
        return {"group": step["device"], "packages": ["numpy", "cv2", "PIL", "torch", "torchvision", "transformers"]}
    return {}


def validate(step):
    if "shortlist" in step and "works" not in step:
        raise ValueError("shortlist requires works")
    marks = any(k in step for k in MARKS)
    if not marks and "works" not in step:
        raise ValueError("Supply works, signatures, logos or wordmarks")
    if "works" in step and "max_distance" not in step:
        raise ValueError("Set max_distance for works")
    if marks and "min_match" not in step:
        raise ValueError("Set min_match for mark templates")
    if not step["scales"] or any(type(s) not in (int, float) or not math.isfinite(s) or s <= 0
                                 for s in step["scales"]):
        raise ValueError("scales needs positive finite factors")
