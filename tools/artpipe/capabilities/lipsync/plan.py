from paths import runtime_path
from math import isfinite


def validate(step):
    if "transcript" in step and "cues" in step:
        raise ValueError("Choose transcript text or timed cues")
    if step["recognizer"] == "phonetic" and ("transcript" in step or "cues" in step):
        raise ValueError("transcript requires pocketSphinx")
    if (step.get("reject_mouth_obstruction") or step.get("clear_drawn_mouth")) and "face" not in step:
        raise ValueError("Mouth obstruction checking and cleanup require a face preview")
    if "mouth_box" in step and "face" not in step:
        raise ValueError("mouth_box belongs to a face picture")
    if "face" in step and not step["preview"]:
        raise ValueError("A face picture is drawn into the preview: set preview=true")
    if "mouth_box" in step:
        box = step["mouth_box"]
        if (len(box) != 4 or not all(type(n) in (int, float) and isfinite(n) and 0 <= n <= 1 for n in box)
                or min(box[2:]) == 0 or box[0] + box[2] > 1 or box[1] + box[3] > 1):
            raise ValueError("mouth_box needs [left, top, width, height] in canvas fractions")


def weights(step, locks):
    return [row for row in locks if row["group"] == "face-points"] if "face" in step else []


def outputs(step):
    files = {"preview.png": {"type": "image", "deliver": True},
             "preview.webm": {"type": "video", "deliver": True}} if step["preview"] else {}
    if "face" in step:
        files["mouths.png"] = {"type": "image", "deliver": True}
    return files


def needs(step):
    commands = [str(runtime_path("packages/gapkit/Rhubarb-Lip-Sync-1.14.0-Linux/rhubarb"))]
    packages = ["numpy"]
    if step["preview"]:
        commands.append("ffmpeg")
        packages.append("PIL")
    if "face" in step:
        packages += ["cv2", "scipy", "torch", "onnxruntime", "safetensors"]
    return {"commands": commands, "packages": packages}
