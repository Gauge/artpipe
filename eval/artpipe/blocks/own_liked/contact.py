"""Build a local review sheet from case folders in the requested order."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def sheet(cases, output):
    cell_w, cell_h = 330, 425
    board = Image.new("RGB", (cell_w * 4, cell_h * ((len(cases) + 1) // 2)), "#202426")
    draw = ImageDraw.Draw(board)
    for index, folder in enumerate(cases):
        staged = "composite" if (folder / "composite.png").is_file() else "foreground"
        for column, (filename, title) in enumerate((("one_pass", "One pass"), (staged, "Staged"))):
            left = cell_w * ((index % 2) * 2 + column)
            top = cell_h * (index // 2)
            draw.text((left + 10, top + 10), f"{folder.parent.name} / {folder.name} / {title}", fill="#f5f5f5")
            path = folder / f"{filename}.png"
            if not path.is_file():
                draw.text((left + 10, top + 50), "Render unavailable", fill="#f5f5f5")
                continue
            with Image.open(path) as image:
                image.thumbnail((cell_w - 20, cell_h - 40), Image.Resampling.LANCZOS)
                board.paste(image, (left + (cell_w - image.width) // 2, top + 30))
    board.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    sheet(args.cases, args.output)
