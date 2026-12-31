"""Generate original, deterministic media and input bindings for CPU audio recipes."""
import json
from pathlib import Path
import wave

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RATE = 24000


def save(folder, name, audio, rate=RATE):
    path = folder / (name + ".wav")
    with wave.open(str(path), "wb") as out:
        out.setparams((1 if audio.ndim == 1 else audio.shape[1], 2, rate, 0, "NONE", ""))
        out.writeframes(np.rint(audio * 32767).astype("<i2").tobytes())
    return path.relative_to(ROOT).as_posix()


def bounce(folder, name, size, fps, marks, pan=0):
    w, h = size
    scene = np.random.default_rng(17).integers(20, 90, (h, w, 3), dtype=np.uint8)
    path = folder / (name + ".mp4")
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not video.isOpened():
        raise RuntimeError("OpenCV needs an MP4 encoder")
    for i in range(3 * fps):
        frame = np.roll(scene, i * pan, axis=1)
        for at, x in marks:
            height = min(.55, 2 * abs(i / fps - at))
            cv2.circle(frame, (round(w * x) + i * pan, round(h * (.75 - height))),
                       round(.05 * h), (250, 248, 240), -1)
        video.write(frame)
    video.release()
    return path.relative_to(ROOT).as_posix()


def line(keys, rate=RATE, harmonics=(1, .35, .14)):
    t = np.arange(rate // 2) / rate
    notes = []
    for key in keys:
        phase = 2 * np.pi * 440 * 2 ** ((key - 69) / 12) * t
        note = sum(a * np.sin((i + 1) * phase) for i, a in enumerate(harmonics))
        notes.append(.32 * note * np.minimum(1, t * 200) * np.exp(-6 * t))
    return np.concatenate(notes)


def main():
    folder = ROOT / "data/artpipe/tmp/audio-examples"
    folder.mkdir(parents=True, exist_ok=False)
    t = np.arange(RATE // 5) / RATE
    tap = save(folder, "tap", .6 * np.cos(2 * np.pi * 340 * t) * np.exp(-32 * t))
    bed = save(folder, "bed", np.random.default_rng(17).normal(0, .035, RATE * 2))
    chime = save(folder, "chime", line([76, 79]))
    track = save(folder, "track", line([60, 62, 67, 65, 62, 60]))
    video = bounce(folder, "bounce", (320, 180), 24, [(.5, .5), (1.5, .5), (2.5, .5)])
    for kind, inputs in {"videofoley": dict(video=video, tap=tap),
                         "ambience": dict(bed=bed, chime=chime),
                         "audio2midi": dict(stem=track)}.items():
        (folder / (kind + ".json")).write_text(json.dumps(inputs), encoding="utf-8")


if __name__ == "__main__":
    main()
