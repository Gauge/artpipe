def validate(step):
    records = step["rights"]
    if len(records) != len(step["images"]):
        raise ValueError("Supply rights for each image in order")
    for i, row in enumerate(records):
        if (not isinstance(row, dict) or row.get("approved") is not True or
                not all(isinstance(row.get(k), str) and row[k].strip() for k in ("license", "consent"))):
            raise ValueError(f"rights[{i}] needs approved=true, license and consent")
    if "buckets" in step and (not step["buckets"] or not all(
            isinstance(b, list) and len(b) == 2 and all(type(n) is int and n > 0 for n in b)
            for b in step["buckets"])):
        raise ValueError("buckets must contain positive [width,height] pairs")
    if len(step["anchor"]) != 2 or not all(type(n) in (float, int) and 0 <= n <= 1 for n in step["anchor"]):
        raise ValueError("anchor needs two fractions")
    if len(step["matte"]) != 3 or not all(type(n) is int and 0 <= n <= 255 for n in step["matte"]):
        raise ValueError("matte needs three RGB bytes")
    if "captions" in step and (len(step["captions"]) != len(step["images"]) or not all(
            isinstance(c, str) and c.strip() for c in step["captions"])):
        raise ValueError("captions needs one nonempty caption per image")


def needs(step):
    packages = ["PIL", "numpy"]
    if "captions" not in step:
        packages.append("tokenizers")
    return {"packages": packages}


def weights(step, locks):
    return [] if "captions" in step else [row for row in locks if row["group"] == "smolvlm"]
