"""Measured Klein wording a caller can ask for, shared by the still brief planner and generate bench."""

import model_profiles as profiles

# The final pack was selected on tuning briefs. Keep the bench comparator frozen.
KLEIN_WORDING = {
    "subject": {
        "environment": "Clean smooth rendering, no film grain, no noise.",
        "humanoid": "One solid connected figure, lit so the whole body is visible.",
        "icon_ui": "Sharp crisp edges, strong contrast with the backdrop.",
        "pattern_symbol": "Sharp crisp edges, strong contrast with the backdrop.",
        "vehicle": "Whole vehicle inside the frame with empty margin on every side.",
        "vfx": "Sharp crisp edges, clean smooth rendering, no blur, no noise.",
    },
    "style": {
        "dark_moody": "Dark moody lighting, low-key, deep shadows, dramatic contrast, a rim light keeps the whole subject visible.",
        "oil_painting": "Oil painting look with thick impasto brush strokes on the subject only; the background is one smooth flat colour with no canvas texture.",
        "photoreal": "Photograph, natural lighting, realistic detail, seamless plain studio backdrop.",
        "retro_vaporwave": "Synthwave style with neon colours on the subject only; the background is one smooth flat colour, no grid, no sun, no glow behind.",
    },
}

# Both held-out measures must hold or improve, with at least one improving.
TUNED_STYLES = (*KLEIN_WORDING["style"], "comic_manga", "pencil_sketch")
STYLE_ALIASES = {
    "photo": "photoreal", "photograph": "photoreal", "photorealistic": "photoreal",
    "oil": "oil_painting", "vaporwave": "retro_vaporwave", "synthwave": "retro_vaporwave",
    "dark and moody": "dark_moody", "comic": "comic_manga", "manga": "comic_manga",
    "comic/manga": "comic_manga", "graphite": "pencil_sketch",
    "stained glass": "stained_glass", "low poly": "low_poly", "lowpoly": "low_poly",
    "low polygon": "low_poly", "paper collage": "paper_collage", "papercut": "paper_collage",
    "paper cut": "paper_collage", "paper cut out": "paper_collage", "paper cut out collage": "paper_collage",
    "cut paper": "paper_collage", "cut paper collage": "paper_collage", "papercraft": "paper_collage",
}


def style_group(style):
    if not isinstance(style, str):
        return ""
    label = style.strip().lower().replace("_", " ").replace("-", " ")
    label = " ".join(label.split())
    return STYLE_ALIASES.get(label, label.replace(" ", "_"))


def plain_klein(step):
    """A picture from words alone on the Klein model the wording was measured on."""
    return (step["kind"] in profiles.DRAW and isinstance(step.get("prompt"), str)
            and {step.get(key, "klein") for key in ("engine", "model", "variant")} == {"klein"}
            and not {"look", "input", "reference", "references"} & step.keys())


def apply(step, subject):
    """Add the measured wording for the subject group the caller names. Without one the prompt stays as it is."""
    if subject is None or not plain_klein(step):
        return
    style = step.get("style")
    group = style_group(style)
    if style and group not in TUNED_STYLES:
        return
    phrase = KLEIN_WORDING["style"].get(group)
    if phrase:
        # Studio-backdrop phrasing applies only when the caller asks for `plain_background: true`.
        if not step.get("plain_background"):
            phrase = {
                "photoreal": "Photograph, natural lighting, realistic detail.",
                "oil_painting": "Oil painting look with thick impasto brush strokes.",
                "retro_vaporwave": "Synthwave style with neon colours.",
            }.get(group, phrase)
        step["style"] = phrase
    prompt = step["prompt"].rstrip()
    if (clause := KLEIN_WORDING["subject"].get(subject)) and prompt:
        step["prompt"] = prompt + (" " if prompt.endswith((".", "!", "?")) else ". ") + clause


# Short structured style IDs that Klein follows too weakly; keyed by normalized `style` field, never scraped from prompts.
WEAK_STYLES = {
    "stained_glass": (
        "stained glass",
        "Stained-glass window showing ..., made of flat pieces of coloured glass joined by thick black lead lines.",
    ),
    "low_poly": (
        "low-poly",
        "Low-poly 3D render of ..., built from few large flat-shaded triangles with hard visible edges, plain single-colour faces, no textures.",
    ),
    "paper_collage": (
        "paper collage",
        "Paper cut-out collage of ..., made only of flat pieces of cut coloured paper in stacked layers.",
    ),
}


def weak_style(step):
    """The weak Klein style ID from the step's explicit `style` field, or None. Never scrapes prompt prose."""
    if (step.get("kind") not in profiles.DRAW or step.get("engine", profiles.default_engine(step)) != "klein"
            or {"look", "input", "reference", "references", "loras", "lora"} & step.keys()):
        return None
    group = style_group(step.get("style"))
    return group if group in WEAK_STYLES else None


def plan_notes(steps):
    """One sentence for each weak style ID of a job, for plan. The prompt stays as it is."""
    found = {}
    for step in steps or ():
        if key := weak_style(step):
            found.setdefault(key, []).append(step["id"])
    return [f"{', '.join(ids)}: Klein follows the short style name \"{WEAK_STYLES[key][0]}\" only weakly. Begin the prompt with: "
            f"\"{WEAK_STYLES[key][1]}\"" for key, ids in found.items()]


def facts():
    return {
        "scope": "Klein still briefs that name a subject_group get its measured clause, and a standalone style name its measured phrase. "
                 "All other briefs and steps keep the caller's wording.",
        "tuned_styles": list(TUNED_STYLES),
        "subject_group": list(KLEIN_WORDING["subject"]),
    }
