"""Create a local index from completed rig summaries."""

import argparse
from html import escape
from pathlib import Path
from urllib.parse import quote

from stack import read_json


def write_gallery(root):
    examples = [(path.parent, read_json(path)) for path in root.glob("*/metrics.json")
                if (path.parent / "index.html").is_file()]
    examples.sort(key=lambda item: (not item[1].get("artist_key"), item[0].name))
    cards = []
    for folder, result in examples:
        href = quote(folder.name)
        title = result.get("title") or folder.name.replace("_", " ")
        preview = "stress.png" if result.get("artist_key") and (folder / "stress.png").is_file() else "lighting.png"
        width, height = result["size"]
        notice = escape(result.get("credit") or "").replace("\n", "<br>")
        credit = f'<p class="credit">{notice}</p>' if notice else ""
        cards.append(
            f'<article><a href="{href}/index.html"><img src="{href}/{preview}"'
            f' alt="{escape(title)} contact sheet" loading="lazy"></a>'
            f'<div><h2><a href="{href}/index.html">{escape(title)}</a></h2>'
            f'<p>{escape(result["mode"])} · {width} × {height} · {len(result["clips"])} clips</p>{credit}</div></article>'
        )
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>External 2D rig showcase</title>
<style>
* {{box-sizing:border-box}} body {{background:#101318;color:#e9edf4;margin:0 auto;max-width:1180px;padding:2rem 1rem;font:16px/1.5 system-ui,sans-serif}}
article {{display:grid;grid-template-columns:min(40%,400px) 1fr;gap:1.4rem;padding:1.2rem 0;border-top:1px solid #39434f}}
article img {{width:100%;height:auto;display:block}} h1,h2 {{line-height:1.15}} h2 {{margin:.2rem 0}} a {{color:#9acbfd}}
p {{color:#c3cbd7}} .credit {{font-size:.85rem;overflow-wrap:anywhere}}
@media(max-width:600px){{article {{grid-template-columns:1fr}}}}
</style>
<h1>External 2D rig showcase</h1>
<p>Motion, lighting and stress diagnostics from local layered assets.</p>
{''.join(cards)}
</html>"""
    (root / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write_gallery(parser.parse_args().root)
