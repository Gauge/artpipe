"""Face, body and hand points of pictures by the local MediaPipe models.

Runs as a program of its own, because MediaPipe is only installed beside ComfyUI:
    python points.py MODELS_FOLDER OUT.json IMAGE...
"""
import json
import sys
from pathlib import Path

ARMS = (("l", 13, (15, 19, 17)), ("r", 14, (16, 20, 18)))


def read(paths, models):
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision
    from PIL import Image

    def asset(name):
        return BaseOptions(model_asset_path=str(Path(models) / name))

    def picture(im):
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(im)))

    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=asset("face_landmarker.task"), num_faces=1,
        min_face_detection_confidence=.15, min_face_presence_confidence=.15))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=asset("pose_landmarker_full.task"), min_pose_detection_confidence=.3))
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=asset("hand_landmarker.task"), num_hands=2, min_hand_detection_confidence=.2))
    out = {}
    for path in paths:
        im = Image.open(path).convert("RGB")
        w, h = im.size
        found = {"hands": []}
        boxes, q = [(0, 0, w, h)], None
        body = pose.detect(picture(im)).pose_landmarks
        if body:
            q = np.array([[p.x * w, p.y * h, p.z * w, p.visibility] for p in body[0]])
            found["body"] = q.round(2).tolist()
            centre = q[:11, :2].mean(0)
            size = 1.5 * max(np.ptp(q[:11, 0]), np.linalg.norm(q[11, :2] - q[12, :2]) * .55, h * .045)
            boxes = [(*(centre - size * k), *(centre + size * k)) for k in (1., 1.3, .8, 1.7)] + boxes
        for box in boxes:  # the finder wants a face that fills the picture
            box = [int(v) for v in box]
            k = 1024 / (box[2] - box[0])
            part = im.crop(box).resize((1024, int((box[3] - box[1]) * k)), Image.LANCZOS)
            seen = face.detect(picture(part)).face_landmarks
            if seen:
                found["face"] = [[round(p.x * part.size[0] / k + box[0], 3), round(p.y * part.size[1] / k + box[1], 3)]
                                 for p in seen[0]]
                break
        for side, elbow, ends in ARMS if q is not None else ():
            centre = q[list(ends), :2].mean(0)
            size = max(.75 * np.linalg.norm(q[ends[0], :2] - q[elbow, :2]), h * .05)
            x0, y0, x1, y1 = (int(v) for v in (*(centre - size), *(centre + size)))
            seen = hand.detect(picture(im.crop((x0, y0, x1, y1)).resize((768, 768), Image.LANCZOS)))
            if seen.hand_landmarks:
                found["hands"].append({"side": side, "score": round(seen.handedness[0][0].score, 3), "points": [
                    [round(p.x * (x1 - x0) + x0, 2), round(p.y * (y1 - y0) + y0, 2)] for p in seen.hand_landmarks[0]]})
        out[str(path)] = found
    return out


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(read(sys.argv[3:], sys.argv[1])))
