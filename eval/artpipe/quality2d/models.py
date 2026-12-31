"""Local model scorers for the 2D quality benchmark. Imported only when scoring.

- Prompt adherence: Qwen3-VL-4B-Instruct answers each yes/no check; the score is the two-way
  softmax of its next-token logits for "Yes" and "No" (Apache-2.0 weights).
- Preference: HPSv2.1 on open_clip ViT-H-14 (Apache-2.0 weights, MIT code).
- Anatomy: MediaPipe hand, face and pose landmarkers (Apache-2.0).
"""

import os
from pathlib import Path

import numpy as np

import metrics

POSE_NAMES = {11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow", 14: "right_elbow",
              15: "left_wrist", 16: "right_wrist", 23: "left_hip", 24: "right_hip",
              27: "left_ankle", 28: "right_ankle"}


def model_dirs():
    """Folders searched for weights, in order: $QUALITY2D_MODELS, $ARTPIPE_DEV_ROOT/models, $ARTPIPE_HOME/models."""
    dirs = [os.environ.get("QUALITY2D_MODELS")]
    if os.environ.get("ARTPIPE_DEV_ROOT"):
        dirs.append(Path(os.environ["ARTPIPE_DEV_ROOT"]) / "models")
    if os.environ.get("ARTPIPE_HOME"):
        dirs.append(Path(os.environ["ARTPIPE_HOME"]) / "models")
    return [Path(d) for d in dirs if d]


def find(rel):
    folders = model_dirs()
    if not folders:
        raise FileNotFoundError("Set QUALITY2D_MODELS, ARTPIPE_DEV_ROOT, or ARTPIPE_HOME to locate benchmark weights")
    for d in folders:
        if (d / rel).exists():
            return d / rel
    raise FileNotFoundError(f"{rel} not found under {[str(d) for d in folders]}; see eval/artpipe/quality2d/README.md")


class Judge:
    """Yes/no answers from Qwen3-VL with token probabilities."""

    def __init__(self, device="cuda", edge=896):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        root = find("qwen3-vl-4b-instruct")
        self.torch, self.device, self.edge = torch, device, edge
        self.processor = AutoProcessor.from_pretrained(root, local_files_only=True)
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            root, local_files_only=True, dtype=dtype).to(device).eval()
        tok = self.processor.tokenizer
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]

    def ask(self, image, questions):
        from PIL import Image
        image = image.convert("RGB")
        image.thumbnail((self.edge, self.edge), Image.Resampling.LANCZOS)
        out = []
        with self.torch.inference_mode():
            for q in questions:
                text = f"Look at the image and answer the question with Yes or No only.\nQuestion: {q}"
                chat = self.processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
                    tokenize=False, add_generation_prompt=True)
                batch = self.processor(text=[chat], images=[image], return_tensors="pt").to(self.device)
                logits = self.model(**batch).logits[0, -1].float()
                out.append(round(metrics.yes_probability(float(logits[self.yes]), float(logits[self.no])), 4))
        return out

    def close(self):
        del self.model
        if self.device != "cpu":
            self.torch.cuda.empty_cache()


class Preference:
    """HPSv2.1 image-text preference score (higher is preferred)."""

    def __init__(self, device="cuda"):
        import torch
        import open_clip
        self.torch, self.device = torch, device
        model, _, self.preprocess = open_clip.create_model_and_transforms("ViT-H-14", pretrained=None)
        state = torch.load(find("hpsv2/HPS_v2.1_compressed.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("state_dict", state))
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = model.to(device, dtype).eval()
        self.dtype = dtype
        self.tokenizer = open_clip.get_tokenizer("ViT-H-14")

    def score(self, image, prompt):
        with self.torch.inference_mode():
            pixels = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device, self.dtype)
            text = self.tokenizer([prompt]).to(self.device)
            a = self.model.encode_image(pixels)
            b = self.model.encode_text(text)
            a = a / a.norm(dim=-1, keepdim=True)
            b = b / b.norm(dim=-1, keepdim=True)
            return round(float((a * b).sum()), 4)

    def close(self):
        del self.model
        if self.device != "cpu":
            self.torch.cuda.empty_cache()


class Landmarks:
    """MediaPipe hand, face and pose landmarkers on the CPU."""

    def __init__(self):
        from mediapipe.tasks.python import BaseOptions, vision
        self.vision = vision
        opts = lambda name: BaseOptions(model_asset_path=str(find(f"mediapipe/{name}")))
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=opts("hand_landmarker.task"), num_hands=8, min_hand_detection_confidence=0.3))
        self.faces = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=opts("face_landmarker.task"), num_faces=6, min_face_detection_confidence=0.3))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=opts("pose_landmarker_full.task"), num_poses=4, min_pose_detection_confidence=0.3))

    def detect(self, image, want_pose=False, heads=()):
        """Count hands and faces. `heads` are boxes (x0, y0, x1, y1) in a 1024 px long-edge frame
        where a small face is searched again after upscaling the crop."""
        import mediapipe as mp
        from PIL import Image
        image = image.convert("RGB")
        rgb = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hands = self.hands.detect(frame)
        faces = self.faces.detect(frame)
        out = {"hands": len(hands.hand_landmarks), "faces": len(faces.face_landmarks),
               "hand_scores": [round(h[0].score, 3) for h in hands.handedness]}
        if heads:
            scale = max(image.size) / 1024
            found = 0
            for x0, y0, x1, y1 in heads:
                crop = image.crop(tuple(round(v * scale) for v in (x0, y0, x1, y1)))
                if min(crop.size) < 8:
                    continue
                factor = max(1.0, 384 / min(crop.size))
                crop = crop.resize((round(crop.width * factor), round(crop.height * factor)), Image.Resampling.LANCZOS)
                data = np.ascontiguousarray(np.asarray(crop, dtype=np.uint8))
                found += bool(self.faces.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=data)).face_landmarks)
            out["faces_full_image"], out["faces"] = out["faces"], max(out["faces"], found)
        pose = None
        if want_pose:
            result = self.pose.detect(frame)
            out["poses"] = len(result.pose_landmarks)
            if result.pose_landmarks:
                h, w = rgb.shape[:2]
                marks = result.pose_landmarks[0]
                # MediaPipe's left and right are the subject's; image coordinates in pixels.
                points = {name: ((marks[i].x * w, marks[i].y * h) if (marks[i].visibility or 0) >= 0.3 else None)
                          for i, name in POSE_NAMES.items()}
                pose = metrics.apose(points)
        return out, pose
