import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.videofoley.run import detect, run, warnings
from capabilities.videofoley.plan import validate


def _write_wav(path, pcm16, rate=48000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm16.tobytes())


def _write_clip(path, frames_u8, fps=16):
    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for i, arr in enumerate(frames_u8):
            Image.fromarray(arr).save(d / f"{i:04d}.png")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-v", "error", "-framerate", str(fps), "-i", str(d / "%04d.png"),
             "-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p", str(path)],
            check=True,
        )


class FoleyTests(unittest.TestCase):
    def test_contact_rises(self):
        import numpy as np
        step = dict(samples=["tap"], motion=False, threshold=.1, cooldown_ms=0,
                    zones=[dict(rect=[0, .5, .5, .5], clips=[0])])
        validate(step)
        for n in (8, 16, 30):
            blank = np.zeros((n, n), np.float32)
            touch = blank.copy()
            touch[n//2:, :n//2] = 220
            hits, count = detect(iter([blank, touch, touch, blank, touch]), 24, step)
            self.assertEqual([h["frame"] for h in hits], [1, 4])
            self.assertEqual(count, 5)
        # Whole-frame change such as noise or a cut is rejected unless relative is off.
        rng = np.random.default_rng(3)
        noise = [rng.uniform(0, 255, (16, 16)).astype(np.float32) for _ in range(4)]
        self.assertEqual(detect(iter(noise), 24, step)[0], [])
        self.assertEqual(len(detect(iter(noise), 24, dict(step, relative=False))[0]), 1)
        # Lowering threshold must not silence a strong local contact when part of the subject also moves outside the zone.
        base = np.zeros((40, 40), np.float32)
        moving = base.copy()
        moving[4:16, 14:26] = 150  # subject body moves outside the floor zone (ambient ~ 0.06)
        moving[20:40, 0:20] = 140  # subject strongly enters the contact zone (raw ~ 0.55, score ~ 0.49)
        sensitive = dict(step, threshold=0.025, zones=[dict(rect=[0, .5, .5, .5], clips=[0])])
        self.assertEqual([h["frame"] for h in detect(iter([base, moving, base]), 24, sensitive)[0]], [1])
        step["zones"][0]["clips"] = [-1]
        with self.assertRaises(ValueError):
            validate(step)

    def test_silent_result_emits_caller_warning_while_audible_contact_stays_clean(self):
        import numpy as np
        import main

        root_tmp = Path(__file__).resolve().parents[2] / "data/artpipe/tmp"
        root_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root_tmp) as td:
            work = Path(td)
            tap = work / "tap.wav"
            _write_wav(tap, (np.sin(np.linspace(0, 80.0, 2400)) * 18000).astype("<i2"))

            # Static 6-frame clip -> zero contacts -> silent foley.wav + caller warning
            still_mp4 = work / "still.mp4"
            _write_clip(still_mp4, [np.full((64, 64, 3), 40, dtype=np.uint8) for _ in range(6)])
            rel_still = still_mp4.relative_to(Path(__file__).resolve().parents[2]).as_posix()
            rel_tap = tap.relative_to(Path(__file__).resolve().parents[2]).as_posix()

            res_silent = main.run(
                main.validate({
                    "seed": 7,
                    "steps": [{
                        "id": "foley_miss",
                        "kind": "videofoley",
                        "video": rel_still,
                        "samples": [rel_tap],
                        "motion": False,
                        "threshold": 0.05,
                        "zones": [{"rect": [0.5, 0.5, 0.4, 0.4], "clips": [0]}],
                    }],
                })
            )
            self.assertTrue(res_silent["ok"])
            self.assertIn("foley_miss", res_silent["warnings"])
            self.assertIn("silent", res_silent["warnings"]["foley_miss"][0])

            # Moving contact in zone -> audible foley.wav + no warning
            frames = [np.full((64, 64, 3), 40, dtype=np.uint8) for _ in range(6)]
            frames[3][36:60, 36:60] = 240
            hit_mp4 = work / "hit.mp4"
            _write_clip(hit_mp4, frames)
            dest_hit = work / "hit_out"
            dest_hit.mkdir()
            run(
                {
                    "video": str(hit_mp4),
                    "samples": [str(tap)],
                    "motion": False,
                    "relative": True,
                    "threshold": 0.05,
                    "cooldown_ms": 0,
                    "seed": 7,
                    "zones": [{"rect": [0.5, 0.5, 0.4, 0.4], "clips": [0]}],
                },
                dest_hit,
                Path,
                None,
            )
            self.assertEqual(warnings({}, dest_hit), [])

            # Default motion=True must also detect contacts on flat/smooth backgrounds without bogus phaseCorrelate warps,
            # while still compensating true camera pans on textured backgrounds.
            dest_default_motion = work / "hit_default_motion"
            dest_default_motion.mkdir()
            run(
                {
                    "video": str(hit_mp4),
                    "samples": [str(tap)],
                    "motion": True,
                    "relative": True,
                    "threshold": 0.06,
                    "cooldown_ms": 0,
                    "seed": 7,
                    "zones": [{"rect": [0.5, 0.5, 0.4, 0.4], "clips": [0]}],
                },
                dest_default_motion,
                Path,
                None,
            )
            cues_def = json.loads((dest_default_motion / "cues.json").read_text(encoding="utf-8"))
            self.assertEqual([c["frame"] for c in cues_def["contacts"]], [3])
            self.assertEqual(warnings({}, dest_default_motion), [])

            rng = np.random.default_rng(17)
            bg = rng.integers(30, 90, (72, 96), dtype=np.uint8)
            pan_frames = []
            for idx in range(8):
                fr = np.roll(bg, idx * 2, axis=1).copy()
                if idx == 4:
                    fr[44:64, 40 + idx * 2 : 60 + idx * 2] = 245
                pan_frames.append(fr.astype(np.float32))
            pan_hits, _ = detect(
                iter(pan_frames),
                24,
                {
                    "samples": ["tap"],
                    "motion": True,
                    "relative": True,
                    "threshold": 0.06,
                    "cooldown_ms": 0,
                    "zones": [{"rect": [40 / 96, 44 / 72, 20 / 96, 20 / 72], "clips": [0]}],
                },
            )
            self.assertEqual([h["frame"] for h in pan_hits], [4])

            # Foley sample extending >= 1 frame past video end emits cut warning
            long_tap = work / "long_tap.wav"
            _write_wav(long_tap, (np.sin(np.linspace(0, 400.0, 24000)) * 18000).astype("<i2"))  # 0.50 s
            dest_cut = work / "hit_cut_out"
            dest_cut.mkdir()
            run(
                {
                    "video": str(hit_mp4),  # 6 frames @ 16 fps = 0.375 s; hit at frame 3 (0.1875 s) + 0.50 s > 0.375 s
                    "samples": [str(long_tap)],
                    "motion": False,
                    "relative": True,
                    "threshold": 0.05,
                    "cooldown_ms": 0,
                    "seed": 7,
                    "zones": [{"rect": [0.5, 0.5, 0.4, 0.4], "clips": [0]}],
                },
                dest_cut,
                Path,
                None,
            )
            cut_warns = warnings({}, dest_cut)
            self.assertEqual(len(cut_warns), 1)
            self.assertIn("0.31 s of sound cut off at video end", cut_warns[0])

            # Trailing silence cut is reported separately, and < 1 frame overhang is ignored
            sil_tap = work / "sil_tap.wav"
            tap_body = (np.sin(np.linspace(0, 80.0, 2400)) * 18000).astype("<i2")  # 0.05 s active
            _write_wav(sil_tap, np.concatenate([tap_body, np.zeros(21600, dtype="<i2")]))  # +0.45 s silence = 0.50 s
            dest_sil_cut = work / "hit_sil_cut_out"
            dest_sil_cut.mkdir()
            run(
                {
                    "video": str(hit_mp4),
                    "samples": [str(sil_tap)],
                    "motion": False,
                    "relative": True,
                    "threshold": 0.05,
                    "cooldown_ms": 0,
                    "seed": 7,
                    "zones": [{"rect": [0.5, 0.5, 0.4, 0.4], "clips": [0]}],
                },
                dest_sil_cut,
                Path,
                None,
            )
            sil_warns = warnings({}, dest_sil_cut)
            self.assertEqual(len(sil_warns), 1)
            self.assertIn("0.31 s of trailing silence cut off at video end", sil_warns[0])
