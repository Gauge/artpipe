import json
import math
import random

from sample_audio import gain_for, sample, stereo, write


def detect(frames, fps, step):
    import numpy as np

    base = next(frames, None)
    if base is None or not math.isfinite(fps) or fps <= 0:
        raise ValueError("expected readable video with a frame rate")
    height, width = base.shape
    boxes = []
    for region in step["zones"]:
        x, y, w, h = region["rect"]
        boxes.append((slice(int(y * height), math.ceil((y + h) * height)),
                      slice(int(x * width), math.ceil((x + w) * width))))
    outside = np.ones((height, width), bool)
    for box in boxes:
        outside[box] = False
    relative = step.get("relative", True) and outside.any()
    last = [-math.inf] * len(boxes)
    if step["motion"]:
        import cv2
        ref_pixels = base[outside] if outside.any() else base
        motion_ready = float(ref_pixels.std()) >= 2.0
    else:
        motion_ready = False
    active = [False] * len(boxes)
    hits = []
    index = 0
    for index, frame in enumerate(frames, 1):
        raw_ambient = float(np.abs(frame[outside] - base[outside]).mean()) / 255 if outside.any() else 0.0
        if motion_ready:
            (dx, dy), confidence = cv2.phaseCorrelate(base, frame)
            if confidence >= 0.15 and abs(dx) < 0.45 * width and abs(dy) < 0.45 * height:
                # Sample current frame in first-frame coordinates when warp aligns the background.
                transform = np.float32([[1, 0, dx], [0, 1, dy]])
                warped = cv2.warpAffine(frame, transform, (width, height), dst=base.copy(),
                                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_TRANSPARENT)
                warped_ambient = float(np.abs(warped[outside] - base[outside]).mean()) / 255 if outside.any() else 0.0
                if not outside.any() or warped_ambient <= raw_ambient + 1e-4:
                    frame = warped
                    raw_ambient = warped_ambient
        # Change across the rest of the frame (cuts, flicker, noise) is not a contact.
        ambient = raw_ambient if relative else 0.0
        for i, box in enumerate(boxes):
            score = float(np.abs(frame[box] - base[box]).mean()) / 255 - ambient
            # Reject whole-frame cuts or flicker while letting a sensitive threshold spot a strong local hit.
            local = not relative or (score > ambient and ambient < 0.20)
            changed = score > step["threshold"] and local
            if changed and not active[i] and (index - last[i]) * 1000 >= fps * step["cooldown_ms"]:
                hits.append(dict(region=i, frame=index, change=score, ambient=ambient))
                last[i] = index
            active[i] = changed
    return hits, index + 1


def run(step, dest, resolve, render):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(resolve(step["video"])))

    def frames():
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        hits, count = detect(frames(), fps, step)
    finally:
        cap.release()
    paths = [resolve(p) for p in step["samples"]]
    rate = 48000
    mix = np.zeros((round(count * rate / fps), 2), np.float32)
    rng = random.Random(step["seed"])
    placements, clips = [], {}
    cut_notes = []
    frame_samples = rate / fps
    for hit in hits:
        i = hit["region"]
        clip = rng.choice(step["zones"][i]["clips"])
        if clip not in clips:
            clips[clip] = stereo(sample(paths[clip], rate), 0)
        seconds = hit["frame"] / fps
        start = round(seconds * rate)
        target = mix[start:start + len(clips[clip])]
        target += clips[clip][:len(target)]
        cut_n = len(clips[clip]) - len(target)
        if cut_n >= frame_samples - 1e-6:
            tail = clips[clip][len(target):]
            what = "trailing silence" if float(np.max(np.abs(tail))) < 1e-3 else "sound"
            cut_notes.append(
                f"Foley sample at {seconds:.2f} s had {cut_n / rate:.2f} s of {what} cut off at video end ({count / fps:.2f} s)."
            )
        placements.append(dict(bus="effects", label=f"region_{i}", start_s=seconds, clip=clip,
                               fade_in_ms=0, fade_out_ms=0))
    gain = gain_for(mix)
    foley_path = write(dest / "foley.wav", mix, rate, gain)
    silent = not bool(np.rint(mix * (32768 * gain)).astype("<i2").any())
    notes = []
    if not hits:
        notes.append("No zone contacts met threshold; foley.wav is silent.")
    elif silent:
        notes.append("Placed samples produced zero amplitude; foley.wav is silent.")
    notes.extend(cut_notes)
    cues = dict(fps=fps, frames=count, contacts=hits, placements=placements, effects=step["samples"],
                duration_s=count / fps, master_gain_db=20 * math.log10(gain),
                **({"warnings": notes} if notes else {}))
    (dest / "cues.json").write_text(json.dumps(cues, indent=2), encoding="utf-8")
    return foley_path


def warnings(step, dest):
    return json.loads((dest / "cues.json").read_text(encoding="utf-8")).get("warnings", [])
