from sample_audio import number, check_clips


def validate(step):
    if not step["zones"]:
        raise ValueError("mark at least one contact region")
    for region in step["zones"]:
        if not isinstance(region, dict) or set(region) != {"rect", "clips"}:
            raise ValueError("use rect with clips")
        rect = region["rect"]
        if not isinstance(rect, list) or len(rect) != 4 or not all(number(v, 0, 1) for v in rect):
            raise ValueError("rect expects normalized x,y,width,height")
        x, y, w, h = rect
        if min(w, h) <= 0 or x + w > 1 or y + h > 1:
            raise ValueError("rect must fit inside the frame")
        check_clips(region["clips"], len(step["samples"]))
