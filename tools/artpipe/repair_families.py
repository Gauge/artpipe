"""What each model family takes: one row per family, read by every part that generates or repairs with it.

A new family needs one row here and its model record. `native` says whether it paints in its own latent under a mask (an edit model redraws the
crop instead). For each work (inpaint, fill, outpaint, img2img) the row holds the fields that choose it and the settings it
takes, or one line why it cannot. `control` and `references` are True or that line.

`picture` says how a picture from words is built, and a repair shares it: the settings the family takes (any other is
refused), whether it makes `tiles`, its empty latent, the type its text encoder loads as, the node its `shift` goes to, and whether an empty negative
is zeroed instead of encoded. Families without it have a graph of their own in visual.py.
"""

KINDS = ("repair", "inpaint", "outpaint", "img2img", "repaint")
WORKS = ("inpaint", "fill", "outpaint", "img2img")
CORE = ("steps", "sampler", "scheduler")
MODEL = ("clip_skip", "prediction", "zsnr", "shift", "vae")
FULL = (*CORE, "cfg", *MODEL, "negative")


def _can(*takes, **fields):
    return {"takes": takes, "set": fields}


_LATENT = dict(inpaint=_can(*FULL, inpaint_latent="noise_mask"), fill=_can(*FULL, method="paint", inpaint_latent="vae_inpaint"),
               outpaint=_can(*FULL), img2img=_can(*FULL))
_WORDS_ONLY = "has no path for a second picture"
_NO_CONTROL = "has no control model"


def _words(*takes, latent="EmptySD3LatentImage", **facts):
    """A family that generates from words and repairs in its own latent with the same settings."""
    return {"native": True, "picture": {"takes": takes, "latent": latent, **facts},
            "inpaint": _can(*takes, inpaint_latent="noise_mask"),
            "fill": _can(*takes, method="paint", inpaint_latent="vae_inpaint"),
            "outpaint": _can(*takes), "img2img": _can(*takes), "control": _NO_CONTROL, "references": _WORDS_ONLY}

ROWS = {
    "sdxl": {"native": True, **_LATENT, "fill": _can(*FULL, method="fill", inpaint_latent="noise_mask"),
             "control": True, "references": True},
    "klein": {"native": False, "inpaint": _can("steps"), "fill": _can(*CORE, "cfg", "negative", method="fill"),
              "outpaint": _can(*CORE, "cfg", "negative", method="fill"),
              "edit": _can(*CORE, "cfg", "negative"),
              "img2img": "generates a whole picture anew only by instruction, which is goal edit",
              "control": "has no control model", "references": True},
    "anime": {"native": True, **_LATENT, "control": "has no control model", "references": _WORDS_ONLY},
    "zimage": {"native": True, "inpaint": _can(*CORE), "fill": _can(*CORE, method="paint"),
               "outpaint": "cannot extend a picture", "img2img": _can(*CORE), "control": True, "references": _WORDS_ONLY},
    "qwenedit": {"native": False, "inpaint": _can("steps"), "fill": _can("steps", method="paint"), "outpaint": _can("steps"),
                 "edit": _can("steps"),
                 "img2img": "generates a whole picture anew only by instruction, which is goal edit",
                 "control": True, "references": True, "only": ("repaint",)},
    "flux1": _words(*CORE, "guidance", "cfg", "negative", "vae", zero_negative=True),
    "krea2": _words(*CORE, "cfg", "negative", "vae", latent="EmptyLatentImage", encoder="krea2", zero_negative=True),
    "chroma": _words(*CORE, "cfg", "negative", "vae", "shift", encoder="chroma", shift="ModelSamplingAuraFlow"),
    "sd15": {**_words(*CORE, "cfg", "negative", "vae", "clip_skip", "prediction", "zsnr", latent="EmptyLatentImage", tiles=True),
             "area": 512 * 768},
}

ENGINES = tuple(ROWS)
NATIVE = tuple(name for name, row in ROWS.items() if row["native"])
EXTENDS = tuple(name for name in NATIVE if isinstance(ROWS[name]["outpaint"], dict))
EDITS = tuple(name for name in ENGINES if name not in NATIVE)


PICTURES = {name: row["picture"] for name, row in ROWS.items() if "picture" in row}
SAMPLING = ("guidance", "shift", "clip_skip", "prediction", "zsnr", "cfg", "negative", "vae")


def refused(family, step):
    """Why this family cannot take a setting of the step, in one line, or None. Only `flux1` has a guidance."""
    row = PICTURES.get(family)
    lost = [key for key in SAMPLING if key in step and (key not in row["takes"] if row else key == "guidance")]
    if lost:
        return f"{family} takes no {', '.join(lost)}" + (f". It takes {', '.join(row['takes'])}" if row else
                                                         ". Guidance is a setting of flux1; here the words are held by cfg")
    if row and step.get("regions"):
        return f"{family} takes no regions. Use sdxl, klein or anime"
    if row and step.get("tileable") and not row.get("tiles"):
        return f"{family} makes no tiles. Use klein, zimage or sdxl"
    return None


def area(family):
    """The pixels this family was trained near, or None for one megapixel."""
    return ROWS.get(family, {}).get("area")


def cannot(family, work, needs=()):
    """Why this family cannot do this work with what the step brings (control, references), in one line, or None."""
    row = ROWS.get(family)
    if row is None:
        return "has no way to change a picture"
    if work == "edit" and work not in row:
        return "cannot follow a whole-picture edit instruction; use repaint with a selection to keep this model"
    return next((value for name in (work, *needs) if isinstance(value := row.get(name), str)), None)


def fields(family, model, work, loras=False):
    """The fields that make this model do this work."""
    row = ROWS.get(family, {}).get(work)
    return dict(row["set"]) if isinstance(row, dict) else {}


def serving(kind, work):
    """The families that take this work in a step of this kind."""
    return tuple(name for name, row in ROWS.items() if isinstance(row.get(work), dict)
                 and (work == "edit" or kind in row.get("only", (kind,))))


def complete(families, repaint):
    """Add the families of this table to the lists of the repair kinds and of the repaint block."""
    for kind, work in (("repair", "inpaint"), ("inpaint", "inpaint"), ("outpaint", "outpaint"), ("img2img", "img2img")):
        known = families.get(kind, ())
        families[kind] = (*known, *(name for name in serving(kind, work) if name not in known and name in families["image"]))
    for names in (repaint["models"], repaint["options"]["engine"]["enum"]):
        names += [name for name in serving("repaint", "inpaint") if name not in names and name in families["image"]]
    families["repaint"] = tuple(repaint["models"])
