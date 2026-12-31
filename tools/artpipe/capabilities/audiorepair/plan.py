"""The model files and packages of the speech denoiser. The filters need neither."""


def install_options():
    return [{"engine": "deepfilternet3"}]


def _model(step):
    return step.get("engine") == "deepfilternet3" and step.get("denoise_db", 12) > 0


def needs(step):
    return {"packages": ["numpy", "scipy", "onnxruntime"]} if _model(step) else {}


def weights(step, locks):
    return [row for row in locks if row["group"] == "deepfilternet3"] if _model(step) else []
