"""Generate three small, original test puppets under the ignored checkout scratch directory."""
from pathlib import Path

from PIL import Image, ImageDraw


def generate(root):
    for variant, (size, body, arm, outline) in enumerate([
        ((256, 256), "#ed9b48", "#168d91", "#203137"),
        ((320, 224), "#877ac9", "#4fcfc5", "#493368"),
        ((224, 280), "#c44357", "#168d91", "#442947"),
    ]):
        dest = root / str(variant)
        (dest / "frames").mkdir(exist_ok=True, parents=True)
        base = Image.new("RGBA", size)
        draw = ImageDraw.Draw(base)
        shape = [draw.rounded_rectangle, draw.ellipse, draw.rectangle][variant]
        shape((56, 38, 150, 202), fill=body, outline=outline, width=4)
        for x in (80, 115):
            draw.ellipse((x, 68, x+10, 82), fill=outline)
            draw.point((x+5, 70), fill="white")
        draw.arc((88, 80, 115, 95), 0, 180, fill=outline, width=3)
        base.save(dest / "body.png")
        base.getchannel("A").save(dest / "body-mask.png")
        for i in range(3):
            sleeve = Image.new("RGBA", size)
            draw = ImageDraw.Draw(sleeve)
            dx, dy = (-4*i, 5*i) if variant == 1 else (3*i, -6*i)
            points = [(147, 110), (161+dx, 145+dy), (189+dx, 168+dy)]
            for width, color in ((36, outline), (28, arm)):
                draw.line(points, fill=color, width=width, joint="curve")
                for x, y in points:
                    r = width // 2
                    draw.ellipse((x-r, y-r, x+r, y+r), fill=color)
            if i == 0:
                sleeve.save(dest / "arm.png")
                sleeve.getchannel("A").save(dest / "arm-mask.png")
                glove = sleeve.copy()
                ImageDraw.Draw(glove).ellipse((168,147,210,189), fill="#edc254", outline=outline, width=4)
                glove.save(dest / "glove.png")
                Image.alpha_composite(base, sleeve).save(dest / "flat.png")
            frame = Image.new("RGBA", size, "#e5e8eb")
            frame.alpha_composite(base)
            frame.alpha_composite(sleeve)
            frame.convert("RGB").save(dest / "frames" / f"{i}.png")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[2] / "tmp/puppet")
