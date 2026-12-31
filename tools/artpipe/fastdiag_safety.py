"""Optional offline image-safety score."""

from functools import lru_cache

from fastdiag_onnx import assets, config, pixels, session

MODEL = "d0gr/falconsai-nsfw-detector-onnx"
REVISION = "7b38a3b35c797361399bcabbea95aa6f4ca87908"
CUTOFF = 0.5
SOURCE = "https://huggingface.co/Falconsai/nsfw_image_detection"


@lru_cache(maxsize=1)
def _model():
    paths = assets("fastdiag-safety", "model.onnx", "config.json", "preprocessor_config.json")
    if paths is None:
        return None
    try:
        weights, labels, preprocessing = paths
        return session(weights), config(labels)["id2label"], config(preprocessing)
    except ImportError:
        return None


def classify(rgb):
    from scipy.special import softmax

    model = _model()
    if model is None:
        return None
    encoder, labels, preprocessing = model
    logits = encoder.run(["logits"], {"pixel_values": pixels(rgb, preprocessing)})[0][0]
    return {labels[str(i)]: float(value) for i, value in enumerate(softmax(logits))}
