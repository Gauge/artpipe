"""Names and addresses of the Artpipe workflow templates in ComfyUI."""

SAMPLE = "artpipe-example-cup.jpg"
MASKED_SAMPLE = "artpipe-example-painted-lemon.png"
NAMED_GRAPH = "workflows/artpipe/graphs/find-by-words.api.json"
DRAFT_NAMES = {"klein": "Generate-with-Klein", "zimage": "Generate-with-Z-Image", "sdxl": "Generate-with-SDXL"}
WHOLE = "Change-the-Whole-Picture"
PAINTED = "Change-a-Painted-Area"
FOREGROUND = "Cut-Out-the-Foreground"
NAMED = "Cut-Out-by-Name"
ENLARGE = "Make-Larger-and-Finer"
TITLES = {
    DRAFT_NAMES["klein"]: "Generate with Klein",
    DRAFT_NAMES["zimage"]: "Generate with Z-Image",
    DRAFT_NAMES["sdxl"]: "Generate with Stable Diffusion XL",
    WHOLE: "Change the whole picture",
    PAINTED: "Change a painted area",
    FOREGROUND: "Cut out what stands in front",
    NAMED: "Cut out by name",
    ENLARGE: "Make larger and finer",
}


def links(port=8188, host="127.0.0.1", *, offered=None):
    """Use ComfyUI's template link, leaving its canvas in graph view."""
    return {title: f"http://{host}:{port}/?template={name}&source=Artpipe"
            for name, title in TITLES.items() if offered is None or name in offered}
