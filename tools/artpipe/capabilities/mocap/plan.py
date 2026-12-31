"""The reference role names follow rig_scene.humanoid."""

LIMBS = {"hips": ("spine", 33, 34)}
for side, n in ((".l", 0), (".r", 1)):
    for chain, offset in ((("upperarm", "lowerarm", "hand"), 11),
                          (("upperleg", "lowerleg", "foot"), 23)):
        for i, (start, stop) in enumerate(zip(chain, chain[1:])):
            a = offset + n + 2*i
            LIMBS[start+side] = (stop+side, a, a+2)
ROLES = set(LIMBS) | {v[0] for v in LIMBS.values()}
FIELD_HINTS = {"end": "num s; greater than start"}


def validate(step):
    import contacts
    contacts.validate(step)
    if step.get("end", float("inf")) <= step["start"]:
        raise ValueError("end must exceed start")
    if step["smoothing"] == 1:
        raise ValueError("smoothing must be below 1")
    names = step["mapping"]
    if set(names) - ROLES or not all(isinstance(n, str) and n.strip() for n in names.values()):
        raise ValueError(f"Map these roles to joint names: {sorted(ROLES)}")
    if len({names.get(r, r) for r in ROLES}) != len(ROLES):
        raise ValueError("Choose unique joint names")
