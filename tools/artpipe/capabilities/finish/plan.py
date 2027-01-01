"""Planning checks of the finish step. No numeric library is loaded here."""
STRENGTHS = ("exposure", "warmth", "contrast", "saturation", "sharpen", "grain")


def validate(step):
    if not any(step.get(name) for name in STRENGTHS):
        raise ValueError(f"finish names no strength, so the picture would stay as it is. Name at least one of {', '.join(STRENGTHS)}, "
                         'for example "sharpen":0.4')
