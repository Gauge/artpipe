"""A drawn figure that walks on the spot stays silent in animqa. Each planted fault is named, at its frame."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import animqa

SIZE, COUNT, BAD = (96, 128), 12, 5


def figure(step, sway=6.):
    """Body, head, two swinging legs and arms, with some detail to look sharp."""
    im = Image.new("RGBA", (SIZE[0] * 3, SIZE[1] * 3))
    d = ImageDraw.Draw(im)
    turn = 2 * math.pi * step / COUNT
    x, y = 144, 170 + 5 * math.sin(2 * turn)
    for side in (0, math.pi):
        foot = x + 3 * sway * math.sin(turn + side)
        d.line((x, y + 50, foot, 350), fill=(60, 60, 110), width=30)
        d.line((x, y - 30, x - 3 * sway * math.sin(turn + side), y + 40), fill=(150, 90, 60), width=20)
    d.rounded_rectangle((x - 40, y - 60, x + 40, y + 60), 20, fill=(170, 60, 50))
    for k in range(-50, 50, 14):
        d.line((x - 34, y + k, x + 34, y + k), fill=(230, 200, 90), width=4)
    d.ellipse((x - 32, y - 120, x + 32, y - 56), fill=(225, 175, 140))
    return im.resize(SIZE, Image.Resampling.LANCZOS)


def walk(count=COUNT):
    return [figure(i) for i in range(count)]


def one(change):
    return lambda frames: [change(f) if i == BAD else f for i, f in enumerate(frames)]


def shifted(frame, x, y=0):
    out = Image.new("RGBA", frame.size)
    out.paste(frame, (x, y))
    return out


def tinted(frame):
    r, g, b, a = frame.split()
    return Image.merge("RGBA", (b, r, g, a))


def brighter(frame):
    out = ImageEnhance.Brightness(frame.convert("RGB")).enhance(1.6).convert("RGBA")
    out.putalpha(frame.getchannel("A"))
    return out


def faint(frame):
    out = frame.copy()
    out.putalpha(frame.getchannel("A").point(lambda v: v * 6 // 10))
    return out


def punched(frame):
    out = frame.copy()
    out.paste((0, 0, 0, 0), (40, 45, 56, 61))
    return out


def specked(frame):
    out = frame.copy()
    out.paste((255, 0, 0, 255), (4, 4, 14, 14))
    return out


def pan(frames):
    return [shifted(frames[0], 3 * i - 16) for i in range(len(frames))]


def swapped(frames):
    out = pan(frames)
    out[4], out[6] = out[6], out[4]
    return out


FAULTS = {
    "pivot_jitter": one(lambda f: shifted(f, 9)),
    "silhouette_pop": one(lambda f: Image.new("RGBA", SIZE, (200, 200, 200, 255))),
    "empty_silhouette": one(lambda f: Image.new("RGBA", SIZE)),
    "light_jump": one(brighter),
    "color_jump": one(tinted),
    "opacity_jump": one(faint),
    "blurred_frame": one(lambda f: f.filter(ImageFilter.GaussianBlur(1.6))),
    "missing_part": one(punched),
    "stray_speck": one(specked),
}
WHOLE = {
    "repeated_frame": lambda F: pan(F)[:BAD] + pan(F)[BAD - 1:BAD] + pan(F)[BAD + 1:],
    "frames_out_of_order": swapped,
    "light_flicker": lambda F: [brighter(f) if i % 2 else f for i, f in enumerate(F)],
    "figure_hops": lambda F: [shifted(f, 0, 5 * (i % 2)) for i, f in enumerate(F)],
    "figure_shakes": lambda F: [shifted(f, 5 * (i % 2)) for i, f in enumerate(F)],
    "loop_repeats_frame": lambda F: F + F[:1],
    "cut_by_edge": lambda F: [shifted(f, -40) for f in F],
    "full_frame_silhouette": lambda F: [Image.alpha_composite(Image.new("RGBA", SIZE, (90, 120, 90, 255)), f) for f in F],
}


class AnimFaultTests(unittest.TestCase):
    def look(self, frames, **options):
        with tempfile.TemporaryDirectory() as room:
            room = Path(room)
            (room / "frames").mkdir()
            for i, frame in enumerate(frames):
                frame.save(room / f"frames/{i:03}.png", compress_level=1)
            path = animqa.animqa({"input": "frames", "fps": 12, **options}, room, lambda p: room / p if p == "frames" else Path(p), None)
            return json.loads(path.read_text())["issues"]

    def test_a_sound_walk_stays_silent(self):
        for loop in (True, False):
            self.assertEqual(self.look(walk(), loop=loop), [])

    def test_a_bad_frame_is_named_with_its_place(self):
        for code, fault in FAULTS.items():
            with self.subTest(code):
                issues = self.look(fault(walk()))
                self.assertIn((code, BAD), [(i["code"], i["frame"]) for i in issues])

    def test_faults_of_the_whole_clip(self):
        for code, fault in WHOLE.items():
            with self.subTest(code):
                self.assertIn(code, {i["code"] for i in self.look(fault(walk()))})

    def test_a_fast_blow_is_no_fault_unless_a_limit_is_asked_for(self):
        reach = (0, 0, 1, 3, 14, 26, 30, 30, 27, 22, 16, 10, 5, 2, 0, 0)
        blow = [shifted(figure(0), x - 10) for x in reach]
        self.assertEqual(self.look(blow, loop=False, check_contacts=False), [])
        self.assertIn("pivot_jitter", {i["code"] for i in self.look(blow, loop=False, check_contacts=False, max_pivot_jitter_px=2)})

    def test_effects_fade_out_and_scatter(self):
        def sparks(step):
            im = Image.new("RGBA", SIZE)
            for k in range(14 - 2 * step):
                x, y = 48 + (step + 2) * 5 * math.cos(k * 2.4), 60 + (step + 2) * 5 * math.sin(k * 2.4)
                ImageDraw.Draw(im).ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 200, 80))
            return im
        self.assertEqual(self.look([sparks(i) for i in range(10)], loop=False, check_contacts=False), [])

    def test_a_scene_without_cutout_is_no_figure(self):
        noise = Image.effect_noise(SIZE, 90).convert("RGBA")
        self.assertEqual(self.look([ImageChops.offset(noise, 2 * i, 0) for i in range(8)], loop=False), [])

    def test_player_visible_faults_are_caught_with_frame_and_place(self):
        # 1. Scale drift (40% shrink across 8 non-looping frames).
        shrunk = []
        base = figure(0)
        for i in range(8):
            s = 1.0 - 0.055 * i
            nw, nh = max(8, round(SIZE[0] * s)), max(8, round(SIZE[1] * s))
            im = Image.new("RGBA", SIZE)
            small = base.resize((nw, nh), Image.Resampling.LANCZOS)
            im.paste(small, ((SIZE[0] - nw) // 2, SIZE[1] - nh - 6))
            shrunk.append(im)
        issues = self.look(shrunk, loop=False, check_contacts=False)
        drift = [i for i in issues if i["code"] == "scale_drift"]
        self.assertTrue(drift, issues)
        self.assertIsNotNone(drift[0]["frame"])
        self.assertIn("box", drift[0].get("place", {}))

        # 2. Every-frame hue flicker.
        flick = [tinted(f) if i % 2 else f for i, f in enumerate(walk(8))]
        issues = self.look(flick, loop=True, check_contacts=False)
        cf = [i for i in issues if i["code"] == "color_flicker"]
        self.assertTrue(cf, issues)
        self.assertIsNotNone(cf[0]["frame"])
        self.assertIn("box", cf[0].get("place", {}))

        # 3. Feet cut off at the bottom edge.
        cut_bot = [shifted(f, 0, 26) for f in walk(6)]
        issues = self.look(cut_bot, loop=True, check_contacts=False)
        cb = [i for i in issues if i["code"] == "cut_by_edge"]
        self.assertTrue(cb, issues)
        self.assertEqual(cb[0]["place"]["region"], "bottom")
        self.assertEqual(len(cb[0]["place"]["box"]), 4)

        # 4. Trapped green backdrop inside an enclosed loop.
        trapped = []
        for f in walk(6):
            im = f.copy()
            d = ImageDraw.Draw(im)
            d.rectangle((42, 48, 54, 68), fill=(40, 240, 40, 255))
            trapped.append(im)
        issues = self.look(trapped, loop=True, check_contacts=False)
        bh = [i for i in issues if i["code"] == "background_in_hole"]
        self.assertTrue(bh, issues)
        self.assertIsNotNone(bh[0]["frame"])
        self.assertEqual(len(bh[0]["place"]["box"]), 4)

        # 5. Short 4-frame loop hopping up and down.
        hops = [shifted(figure(0), 0, -10 if i % 2 else 0) for i in range(4)]
        issues = self.look(hops, loop=True, check_contacts=False)
        hp = [i for i in issues if i["code"] == "figure_hops"]
        self.assertTrue(hp, issues)
        self.assertIsNotNone(hp[0]["frame"])
        self.assertIn("box", hp[0].get("place", {}))

        # 6. Sliding feet in a walk on the spot (both feet grounded, skating back and forth).
        skating = []
        offsets = (0, 6, 12, 6, 0, -6, -12, -6)
        for dx in offsets:
            im = Image.new("RGBA", (128, 128))
            d = ImageDraw.Draw(im)
            d.ellipse((50, 14, 78, 42), fill=(225, 175, 140, 255))
            d.rectangle((46, 42, 82, 86), fill=(170, 60, 50, 255))
            # Both feet stay planted at ground y=118 while sliding left and right.
            d.line((56, 86, 50 + dx, 116), fill=(60, 60, 110, 255), width=10)
            d.rectangle((42 + dx, 112, 58 + dx, 119), fill=(40, 40, 80, 255))
            d.line((72, 86, 78 - dx, 116), fill=(60, 60, 110, 255), width=10)
            d.rectangle((70 - dx, 112, 86 - dx, 119), fill=(40, 40, 80, 255))
            skating.append(im)
        issues = self.look(skating, loop=True)
        fs = [i for i in issues if i["code"] == "foot_slide"]
        self.assertTrue(fs, issues)
        self.assertIsNotNone(fs[0]["frame"])
        self.assertEqual(fs[0]["place"]["region"], "ground")
        self.assertEqual(len(fs[0]["place"]["box"]), 4)


if __name__ == "__main__":
    unittest.main()
