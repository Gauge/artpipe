"""Reuse the pinned still upscaler and its standard ComfyUI loader."""
import model_profiles
from video_clip import accept_sequence as accept_file


def weights(step, locks):
    return model_profiles.weight_rows({"upscale": model_profiles.metadata("upscale")}, locks)
