"""A tiny stand-in for the pinned resvg-py so unit tests never read the shared runtime.

It fills the path subset the vectorise block emits (M/L/C/Z, even-odd, clip-path groups, no anti-aliasing). The real rasteriser
is exercised by the corpus bench (`art bench vectorise`), never here."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

import vectorise

SS = 8  # supersampling per axis; OpenCV also fills the rim, half a sample too much
__version__ = "0.5.0-fake"
__resvg_version__ = "fake"


def _flatten(sp):
    pts = [sp["start"]]
    for kind, p0, p1, c1, c2 in sp["segments"]:
        if kind == "C":
            t = np.linspace(0, 1, 9)[1:, None]
            a, b, c, d = (np.array(q, float) for q in (p0, c1, c2, p1))
            pts.extend(map(tuple, (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d))
        else:
            pts.append(p1)
    return np.array(pts, float)


def svg_to_bytes(svg_string, dpi=96.0, background=None, skip_system_fonts=True, resources_dir=None, shape_rendering=None):
    root = ET.fromstring(svg_string)
    w, h = int(float(root.get("width"))), int(float(root.get("height")))
    vb = [float(v) for v in re.split(r"[ ,]+", root.get("viewBox").strip())]
    sx, sy = w / vb[2], h / vb[3]
    canvas = np.zeros((h, w, 4), np.uint8)
    if background:
        canvas[...] = [int(background.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)] + [255]
    parent = {child: node for node in root.iter() for child in node}
    clips = {node.get("id"): node for node in root.iter() if node.tag.endswith("clipPath")}

    def coverage(el):
        mask = np.zeros((h * SS, w * SS), np.uint8)
        for sp in vectorise._path_to_subpaths_abs(el.get("d", "")):
            pts = (_flatten(sp) - [vb[0], vb[1]]) * [sx * SS, sy * SS]
            one = np.zeros((h * SS, w * SS), np.uint8)
            cv2.fillPoly(one, [np.rint((pts - 0.5) * 16).astype(np.int32)], 1, shift=4)      # OpenCV counts from pixel centres
            mask ^= one
        return mask

    def ancestors(el):
        while el in parent:
            el = parent[el]
            yield el

    for el in root.iter():
        if not el.tag.endswith("path") or any(a.tag.endswith(("defs", "clipPath")) for a in ancestors(el)):
            continue
        fill = el.get("fill", "#000000")
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", fill):
            continue
        mask = coverage(el)
        for group in ancestors(el):
            if ref := re.fullmatch(r"url\(#(.+)\)", group.get("clip-path", "")):
                clip = np.zeros_like(mask)
                for shape in clips[ref.group(1)].iter():
                    if shape.tag.endswith("path"):
                        clip |= coverage(shape)
                mask &= clip
        cover = mask.reshape(h, SS, w, SS).mean(axis=(1, 3)) >= 0.5  # 50% coverage, like a crisp-edge render
        canvas[cover] = [int(fill[i:i + 2], 16) for i in (1, 3, 5)] + [255]
    out = io.BytesIO()
    Image.fromarray(canvas, "RGBA").save(out, "PNG")
    return out.getvalue()
