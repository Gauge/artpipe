FAULTS = ("crackle", "traffic", "water", "voice", "hum", "static", "knock")


def validate(step):
    if not step["prompt"].strip():
        raise ValueError("prompt needs the words the takes were made from")
    unknown = [name for name in step.get("allow", []) if name not in FAULTS]
    if unknown:
        raise ValueError(f"allow does not know {unknown}. Use {', '.join(FAULTS)}")


MOSS_LICENCE = {"license": "Apache-2.0 + MIT", "notice": "Retain the license notices."}


def licence(step):
    """The second engine only runs when no take is good, so the plan names it as possible."""
    return {"second_engine": {"engine": "moss", "used": "only when no take is good", **MOSS_LICENCE}} if step.get("second_engine") == "moss" else {}
