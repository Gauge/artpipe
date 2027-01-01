import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
import vid2sheet
from capabilities.videocut import plan, run


class VideocutTests(unittest.TestCase):
    def test_picture_frames_and_sound_share_the_clock_of_the_selected_video_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = root / "two-video-streams.mkv"
            subprocess.run([
                "ffmpeg", "-v", "error", "-threads", "1", "-filter_threads", "1", "-filter_complex_threads", "1",
                "-f", "lavfi", "-i", "color=red:s=32x24:r=4:d=0.5",
                "-itsoffset", "0.5", "-f", "lavfi", "-i", "color=blue:s=64x48:r=8:d=0.5",
                "-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.5",
                "-map", "0:v", "-map", "1:v", "-map", "2:a", "-c:v", "ffv1", "-threads", "1", "-c:a", "pcm_s16le",
                "-disposition:v:0", "0", "-disposition:v:1", "default", str(clip),
            ], check=True)
            source = run._load_source(clip, root, 0, True)
            self.assertEqual(source["fps"], 8)
            self.assertEqual(source["size"], (64, 48))
            self.assertEqual(len(source["paths"]), 4)
            with Image.open(source["paths"][0]) as image:
                self.assertGreater(image.convert("RGB").getpixel((16, 8))[2], 230)
            self.assertLess(np.flatnonzero(np.abs(source["audio"][:, 0]) > .01)[0], 100)

    def _make_seq(self, root: Path, name: str, count: int, color: tuple[int, int, int], fps: int = 10) -> Path:
        folder = root / name
        (folder / "frames").mkdir(parents=True)
        for i in range(count):
            shade = tuple(min(255, c + i * 6) for c in color)
            Image.new("RGBA", (64, 48), (*shade, 255)).save(folder / "frames" / f"{i:04d}.png")
        return vid2sheet.write_sequence(folder, count, fps, [64, 48], [32, 24], "center", False, "normal")

    def _make_mp4_with_tone(self, root: Path, name: str, seconds: float = 1.0, fps: int = 10, hz: float = 440.0) -> Path:
        seq = self._make_seq(root, name + "_src", int(round(seconds * fps)), (180, 70, 40), fps=fps)
        wav_path = root / f"{name}.wav"
        sr = 48000
        t = np.arange(int(round(seconds * sr))) / sr
        pcm = np.rint(0.35 * np.sin(2 * np.pi * hz * t) * 32767).astype("<i2")
        with wave.open(str(wav_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        out_mp4 = root / f"{name}.mp4"
        vcodec, vflags = run.film_encode.mp4((64, 48))
        subprocess.run(
            ["ffmpeg", "-y", "-nostdin", "-v", "error", "-framerate", str(fps),
             "-i", str(seq.parent / "frames/%04d.png"), "-i", str(wav_path),
             "-c:v", vcodec, *vflags, "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out_mp4)],
            check=True,
        )
        return out_mp4

    def _cut(self, root, *clips, **fields):
        dest = Path(tempfile.mkdtemp(dir=root))
        run.run(registry.normalize({"kind": "videocut", "clips": [str(c) for c in clips], **fields}), dest, Path, None)
        return dest

    def test_a_late_sound_track_stays_late(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip, late = self._make_mp4_with_tone(root, "tone"), root / "late.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(clip), "-itsoffset", "0.4", "-i", str(clip),
                            "-map", "0:v", "-map", "1:a", "-c", "copy", str(late)], check=True)
            with wave.open(str(self._cut(root, late) / "audio.wav")) as w:
                sound = np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2)[:, 0].astype(int))
        self.assertAlmostEqual(np.argmax(sound > 3000) / 48000, 0.4, delta=.03)

    def test_the_default_sound_track_uses_its_own_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self._make_mp4_with_tone(root, "first", hz=440)
            second = self._make_mp4_with_tone(root, "second", hz=880)
            clip = root / "commentaire tardif.mp4"
            subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(second), "-itsoffset", "0.4",
                            "-i", str(first), "-map", "0:v", "-map", "1:a", "-map", "0:a", "-c:v", "copy",
                            "-c:a", "aac", "-ac:a:1", "2", "-disposition:a:0", "0", "-disposition:a:1", "default",
                            str(clip)], check=True)
            with wave.open(str(self._cut(root, clip) / "audio.wav")) as w:
                sound = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2)[:, 0].astype(float)
        self.assertAlmostEqual(np.argmax(np.abs(sound) > 3000) / 48000, 0, delta=.03)
        frequencies = np.abs(np.fft.rfft(sound[24000:43200]))
        self.assertAlmostEqual(np.argmax(frequencies) * 48000 / 19200, 880, delta=3)

    def test_requested_audio_reports_an_unreadable_track(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = self._make_mp4_with_tone(root, "damaged-audio")
            packets = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                      "packet=pos,size", "-of", "json", str(clip)],
                                     capture_output=True, text=True, check=True)
            with clip.open("r+b") as stream:
                for packet in json.loads(packets.stdout)["packets"]:
                    stream.seek(int(packet["pos"]))
                    stream.write(bytes(int(packet["size"])))
            with self.assertRaisesRegex((RuntimeError, ValueError), "audio decode failed"):
                self._cut(root, clip)
            self._cut(root, clip, keep_audio=False)

    def test_a_bad_packet_or_an_empty_track_does_not_stop_the_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = self._make_mp4_with_tone(root, "scratched")
            empty = root / "empty track.mp4"
            subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(clip), "-ss", "50", "-i", str(clip),
                            "-map", "0:v", "-map", "1:a", "-c", "copy", str(empty)], check=True)
            packets = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                                 "packet=pos,size", "-of", "json", str(clip)],
                                                capture_output=True, text=True, check=True).stdout)["packets"]
            bad = packets[len(packets) // 2]
            with clip.open("r+b") as stream:
                stream.seek(int(bad["pos"]))
                stream.write(bytes(int(bad["size"])))
            with wave.open(str(self._cut(root, clip) / "audio.wav")) as w:
                sound = np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(int))
            self.assertGreater((sound > 100).mean(), .8)
            self.assertFalse((self._cut(root, empty) / "audio.wav").exists())

    def test_a_very_short_sound_keeps_its_place_at_another_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = self._make_mp4_with_tone(root, "short sound", hz=1000)
            for speed in (.5, 2):
                with self.subTest(speed=speed):
                    dest = self._cut(root, clip, fps=50, cuts=[{"start": .1, "end": .1 + .02 * speed, "speed": speed}])
                    with wave.open(str(dest / "audio.wav")) as w:
                        sound = np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(int))
                    self.assertGreater((sound > 100).mean(), .5)

    def test_colours_survive_a_chain_of_films(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            y, x = np.mgrid[:128, :192]
            still = np.stack([60 + 40 * np.sin(x / 9), 130 + 50 * np.cos(y / 7), 50 + x / 4, np.full(x.shape, 255)], -1).astype(np.uint8)
            (root / "s/frames").mkdir(parents=True)
            for i in range(4):
                Image.fromarray(still).save(root / f"s/frames/{i:04d}.png")
            clip = vid2sheet.write_sequence(root / "s", 4, 12, [192, 128], [96, 64], "center", False, "normal")
            for _ in range(3):
                dest = self._cut(root, clip)
                clip = dest / "video.mp4"
            tags = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=color_space,color_range,color_transfer", "-of",
                                   "csv=p=0", str(clip)], capture_output=True, text=True, check=True).stdout
            shift = np.asarray(Image.open(dest / "frames/0002.png"), float)[..., :3].mean((0, 1)) - still[..., :3].mean((0, 1))
        self.assertEqual(tags.count("bt709"), 2)
        self.assertLess(np.abs(shift).max(), 1.2)

    def test_nearly_equal_shapes_fill_the_picture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self._make_seq(root, "a", 2, (180, 70, 40))
            edge = {}
            for name, size in (("near", (62, 48)), ("square", (48, 48))):
                folder = root / name / "frames"
                folder.mkdir(parents=True)
                for i in range(2):
                    Image.new("RGB", size, (200, 200, 200)).save(folder / f"{i:04d}.png")
                edge[name] = np.asarray(Image.open(self._cut(root, first, folder) / "frames/0002.png"))[:, 0, :3].mean()
        self.assertEqual(edge, {"near": 200, "square": 0})

    def test_one_frame_reverse_uses_the_frame_inside_the_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = self._make_seq(root, "source", 4, (20, 10, 0))
            for reverse in (False, True):
                with self.subTest(reverse=reverse):
                    dest = self._cut(root, clip, start=0.1, end=0.2, reverse=reverse)
                    with Image.open(dest / "frames/0000.png") as image:
                        self.assertEqual(image.getpixel((0, 0)), (26, 16, 6, 255))

    def test_crossfade_does_not_mix_in_hidden_colour(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            red = self._make_seq(root, "red", 2, (255, 0, 0))
            clear = self._make_seq(root, "clear", 2, (0, 0, 255))
            for path in (clear.parent / "frames").glob("*.png"):
                Image.new("RGBA", (64, 48), (0, 0, 255, 0)).save(path)
            dest = self._cut(root, red, clear, crossfade_s=0.1)
            with Image.open(dest / "frames/0001.png") as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 6, 6, 128))

    def test_a_changing_frame_rate_keeps_its_times(self):
        """Ten frames at 20 fps and then ten at 5 fps: the picture that starts at 0.5 s has to start there in the cut too."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq, clip = self._make_seq(root, "v", 20, (10, 10, 10)), root / "v.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "20", "-i", str(seq.parent / "frames/%04d.png"), "-vf",
                            "setpts='if(lt(N,10),N/20,0.5+(N-10)/5)/TB'", "-fps_mode", "vfr", "-enc_time_base", "1/1000",
                            "-c:v", "mpeg4", "-q:v", "1", str(clip)], check=True)
            dest = self._cut(root, clip)
            fps = json.loads((dest / "videocut.json").read_text())["fps"]
            red = [np.asarray(Image.open(p))[..., 0].mean() for p in sorted((dest / "frames").glob("*.png"))]
        self.assertAlmostEqual(next(i for i, v in enumerate(red) if v > 10 + 9.5 * 6) / fps, 0.5, delta=1.1 / fps)

    def test_transparent_frames_stand_on_the_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = self._make_seq(root, "clear", 3, (0, 0, 0))
            for frame in (root / "clear/frames").glob("*.png"):
                Image.new("RGBA", (64, 48)).save(frame)
            for colour, want in ((None, 0), ("#c8c8c8", 200)):
                dest = root / f"out{want}"
                dest.mkdir()
                step = {"kind": "videocut", "clips": [str(seq)], **({"background": colour} if colour else {})}
                mp4 = run.run(registry.normalize(step), dest, Path, None)
                raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                     capture_output=True, check=True).stdout
                self.assertAlmostEqual(np.frombuffer(raw, np.uint8).mean(), want, delta=4)
                self.assertEqual(Image.open(dest / "frames/0000.png").getpixel((5, 5))[3], 0)
        with self.assertRaisesRegex(ValueError, "#rrggbb"):
            plan.validate({"clips": ["a.mp4"], "background": "grey"})

    def test_a_moving_figure_leaves_no_specks_on_flat_ground(self):
        ground, count = (200, 155, 174), 80
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src/frames").mkdir(parents=True)
            covered = []
            for i in range(count):
                image = Image.new("RGBA", (384, 256), (*ground, 255))
                draw = ImageDraw.Draw(image)
                x, y, turn = 192 + 96 * np.sin(i / 9), 128 + 30 * np.sin(i / 5), 0.3 * np.sin(i / 6)
                for k in range(12):
                    angle, reach = turn + k * np.pi / 6, 38 if k % 2 else 77
                    draw.polygon([(x, y), *((x + reach * np.cos(a), y + reach * np.sin(a)) for a in (angle - .2, angle + .2))],
                                 fill=((20, 20, 30), (250, 240, 120), (40, 120, 60))[k % 3])
                image.save(root / "src/frames" / f"{i:04d}.png")
                drawn = (np.asarray(image)[..., :3] != ground).any(-1)
                covered.append(np.asarray(Image.fromarray(drawn).convert("L").filter(ImageFilter.MaxFilter(17))) > 0)
            seq = vid2sheet.write_sequence(root / "src", count, 24, [384, 256], [192, 128], "center", False, "normal")
            dest = root / "out"
            dest.mkdir()
            mp4 = run.run(registry.normalize({"kind": "videocut", "clips": [str(seq)]}), dest, Path, None)
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                 capture_output=True, check=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, 256, 384, 3).astype(int)
        self.assertEqual(count, len(frames))
        flat = np.median(frames[0][~covered[0]], axis=0)
        specks = [int(((np.abs(f - flat).max(-1) > 25) & ~near).sum()) for f, near in zip(frames, covered)]
        # Without the short key frame distance it is 31. A few pixels come and go with the colour matrix.
        self.assertLessEqual(max(specks), 12, specks)

    def test_validate_rejects_bad_cuts_and_odd_dimensions(self):
        base = registry.normalize({"kind": "videocut", "clips": ["a.mp4"]})
        with self.assertRaisesRegex(ValueError, "even integer"):
            plan.validate({**base, "width": 63})
        with self.assertRaisesRegex(ValueError, "greater than start"):
            plan.validate({**base, "start": 1.0, "end": 0.5})
        with self.assertRaisesRegex(ValueError, "0..0"):
            plan.validate({**base, "cuts": [{"clip": 2, "start": 0, "end": 1}]})

    def test_join_trim_crossfade_and_audio_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip_a = self._make_mp4_with_tone(root, "a", seconds=1.0, fps=10, hz=330.0)
            seq_b = self._make_seq(root, "b", count=8, color=(40, 120, 210), fps=10)
            dest = root / "out"
            dest.mkdir()
            step = registry.normalize({
                "kind": "videocut",
                "clips": [str(clip_a), str(seq_b)],
                "cuts": [
                    {"clip": 0, "start": 0.1, "end": 0.7},
                    {"clip": 1, "start": 0.0, "end": 0.6, "reverse": True},
                ],
                "crossfade_s": 0.2,
            })
            plan.validate(step)
            mp4 = run.run(step, dest, Path, None)
            self.assertTrue(mp4.is_file())
            self.assertTrue((dest / "audio.wav").is_file())
            self.assertTrue((dest / "frames.json").is_file())
            report = json.loads((dest / "videocut.json").read_text())
            # 6 frames + 6 frames - 2 frame crossfade = 10 frames @ 10 fps = 1.0 s
            self.assertEqual(report["frames"], 10)
            self.assertEqual(report["crossfade_frames"], [2])
            self.assertTrue(report["has_audio"])
            self.assertEqual(run.measure(step, mp4), {"nonempty_clip": True})

    def test_the_sound_is_a_named_output_where_there_is_one(self):
        import contract
        import execution
        import main
        from runs import Run

        step = {"kind": "videocut", "clips": ["a.mp4"]}
        self.assertEqual(contract.outputs(step, {})["audio.wav"], "audio")
        self.assertNotIn("audio.wav", contract.outputs({**step, "keep_audio": False}, {}))
        with tempfile.TemporaryDirectory(dir=main.ROOT / "data/artpipe/tmp") as tmp:
            home, tree = Path(tmp) / "runtime", Path(tmp) / "checkout"
            home.mkdir()
            tree.mkdir()
            self._make_mp4_with_tone(tree, "loud")
            self._make_seq(tree, "mute", count=4, color=(40, 120, 210))
            with (patch.object(main, "ROOT", tree), patch.object(main, "OUT", home / "output/artpipe"),
                  patch.object(main, "locks", return_value=[]), patch.object(execution, "_backend", return_value={"test": 1}),
                  patch.object(execution, "fingerprint", return_value={"code": "1"})):
                for clip, sound in (("loud.mp4", True), ("mute/frames.json", False)):
                    with self.subTest(clip=clip):
                        result = main.run({"goal": "videocut", "clips": [clip], "seed": 1})
                        cut = Run(tree, result["manifest"], home)
                        name, = cut.done
                        self.assertEqual("audio.wav" in cut.done[name]["delivery"], sound)
                        self.assertEqual("audio.wav" in {row["path"] for row in cut.outputs(name).values()}, sound)
                        packed = home / cut.bundle([name])["review"]
                        self.assertEqual((packed.parent / name / "audio.wav").is_file(), sound)

    def test_a_turned_clip_stays_upright_and_long_clips_stay_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip, turned = self._make_mp4_with_tone(root, "a"), root / "turned.mp4"
            subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-display_rotation", "90", "-i", str(clip), "-c", "copy",
                            str(turned)], check=True)
            dest = root / "out"
            dest.mkdir()
            held = []
            read = run._fit_rgba
            with patch.object(run, "_fit_rgba", side_effect=lambda *a: held.append(len(list(dest.glob("frames/*")))) or read(*a)):
                run.run(registry.normalize({"kind": "videocut", "clips": [str(turned)]}), dest, Path, None)
            self.assertEqual(json.loads((dest / "videocut.json").read_text())["size"], [48, 64])
            self.assertEqual(held, list(range(10)))  # each picture is read only when it is written

    def test_overhanging_source_audio_warns_for_sound_or_trailing_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = root / "f.png"
            from PIL import Image
            Image.new("RGBA", (32, 32), (60, 90, 120, 255)).save(frame)
            sr = run.AUDIO_RATE
            tone = (0.3 * np.sin(2.0 * np.pi * 330.0 * np.arange(int(1.8 * sr)) / sr)).astype(np.float32)
            stereo_sound = np.stack([tone, tone], axis=1)
            stereo_sil = np.concatenate([stereo_sound[: int(0.8 * sr)], np.zeros((sr, 2), dtype=np.float32)], axis=0)

            for tag, audio, expected_word in (("sound", stereo_sound, "overhanging sound"), ("sil", stereo_sil, "overhanging trailing silence")):
                dest = root / f"out_{tag}"
                dest.mkdir()
                fake_src = {"fps": 10.0, "size": (32, 32), "paths": [frame] * 10, "audio": audio}
                with patch.object(run, "_load_source", return_value=fake_src):
                    step = registry.normalize({"kind": "videocut", "clips": ["dummy.mp4"]})
                    run.run(step, dest, Path, None)
                warns = run.warnings(step, dest)
                self.assertEqual(len(warns), 1)
                self.assertIn("0.80 s", warns[0])
                self.assertIn(expected_word, warns[0])

            # An end past the picture asks for sound that is lost too, one inside the clip is a cut on purpose.
            for end, lost in ((2, "0.80 s"), (1.5, "0.50 s"), (.6, None)):
                dest = root / f"out_end_{end}"
                dest.mkdir()
                step = registry.normalize({"kind": "videocut", "clips": ["dummy.mp4"], "end": end})
                with patch.object(run, "_load_source", return_value=dict(fake_src, audio=stereo_sound)):
                    run.run(step, dest, Path, None)
                self.assertEqual([lost in w for w in run.warnings(step, dest)], [True] if lost else [])


if __name__ == "__main__":
    unittest.main()
