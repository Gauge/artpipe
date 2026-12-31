"""Structured caption delivery. Parse back the constrained profiles we write."""
from fractions import Fraction
from html import escape, unescape
import math
import re
import xml.etree.ElementTree as ET

from subtitles import MAX_SRT_MS, MAX_VTT_MS, _clean_text, _escape, _timestamp

TT = "http://www.w3.org/ns/ttml"
XML = "{http://www.w3.org/XML/1998/namespace}"
META = "{" + TT + "#metadata}"
STYLE = "{" + TT + "#styling}"
PARAM = "{" + TT + "#parameter}"


def _text(value):
    return _clean_text(value)


def _regions(regions):
    if not isinstance(regions, dict):
        raise ValueError("regions must map names to percentage rectangles")
    for name, box in regions.items():
        if (not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name)
                or not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) or not 0 <= v <= 100 for v in box)):
            raise ValueError("Use region IDs with [left,top,width,height] percentages")
        x, y, w, h = box
        if not w or not h or x + w > 100 or y + h > 100:
            raise ValueError("Region lies outside the viewport")
    return regions


def prepare(raw, fmt, offset_ms):
    doc = raw if isinstance(raw, dict) else {"cues": raw}
    cues = doc.get("cues")
    if not isinstance(cues, list) or not cues:
        raise ValueError("Expected non-empty cues")
    base = doc.get("timebase", [1, 1])
    if (not isinstance(base, list) or len(base) != 2
            or any(type(v) != int or v <= 0 for v in base)):
        raise ValueError("timebase needs positive integer seconds per unit [numerator,denominator]")
    unit = Fraction(*base)
    offset = Fraction(str(offset_ms)) / 1000
    rate = math.lcm(unit.denominator, offset.denominator, 1000) if fmt == "ttml" else 1000
    regions = _regions(doc.get("regions", {}))
    times, rows = [], []

    def span(item):
        ticks = []
        for key in ("start", "end"):
            value = item.get(key)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError("Expected nonnegative finite start and end")
            at = Fraction(str(value)) * unit + offset
            if not 0 <= at * 1000 <= (MAX_SRT_MS if fmt == "srt" else MAX_VTT_MS):
                raise ValueError("Shifted timestamp outside delivery range")
            ticks.append(int(at * rate + Fraction(1, 2)))
            times.append(at)
        if ticks[0] >= ticks[1]:
            raise ValueError("Interval collapses on the delivery clock")
        return ticks

    last = -1
    for cue in cues:
        if not isinstance(cue, dict):
            raise ValueError("Expected a cue object")
        start, end = span(cue)
        if cue["start"] < last:
            raise ValueError("Cue starts must be monotonic")
        last = cue["start"]
        if not isinstance(cue.get("text"), str):
            raise ValueError("Expected cue text")
        text = "\n".join(_text(line) for line in cue["text"].replace("\r\n", "\n").split("\n"))
        speaker = _text(cue["speaker"]) if "speaker" in cue else ""
        lang, region = cue.get("language", ""), cue.get("region", "")
        if "language" in cue and (not isinstance(lang, str)
                                or not re.fullmatch("[A-Za-z]{1,8}(-[A-Za-z0-9]{1,8})*", lang)):
            raise ValueError("Expected a language tag")
        if "region" in cue and (not isinstance(region, str) or region not in regions):
            raise ValueError("Unknown cue region")
        if not isinstance(cue.get("words", []), list):
            raise ValueError("words must be a list")
        words, cursor, prior = [], 0, cue["start"]
        for word in cue.get("words", []):
            if not isinstance(word, dict):
                raise ValueError("Expected timed word objects")
            a, b = span(word)
            token = _text(word.get("text"))
            pos = text.find(token, cursor)
            if pos < 0 or not prior <= word["start"] < word["end"] <= cue["end"]:
                raise ValueError("Timed words must follow the text in order and fit their cue")
            words.append((pos, token, a, b))
            prior, cursor = word["end"], pos + len(token)
        rows.append(dict(start=start, end=end, text=text, speaker=speaker, language=lang,
                         region=region, words=words))
    return dict(fmt=fmt, rate=rate, regions=regions, rows=rows, times=times, unit=unit)


def _vtt(row):
    text, cursor, payload = row["text"], 0, ""
    for pos, token, start, _ in row["words"]:
        payload += escape(text[cursor:pos], quote=False)
        if start > row["start"]:
            payload += "<" + _timestamp(start, ".") + ">"
        payload += escape(token, quote=False)
        cursor = pos + len(token)
    payload += escape(text[cursor:], quote=False)
    for tag, key in (("lang", "language"), ("v", "speaker")):
        if row[key]:
            payload = f"<{tag} {escape(row[key], quote=False)}>{payload}</{tag}>"
    return payload


def _ttml(doc):
    root = ET.Element("tt", {"xmlns": TT, "xmlns:ttp": TT + "#parameter",
                             "xmlns:tts": TT + "#styling", "xmlns:ttm": TT + "#metadata",
                             "xml:lang": "", "ttp:timeBase": "media", "ttp:tickRate": str(doc["rate"])})
    head = ET.SubElement(root, "head")
    agents = {}
    for row in doc["rows"]:
        name = row["speaker"]
        if name and name not in agents:
            agent = agents[name] = f"speaker{len(agents)}"
            node = ET.SubElement(head, "ttm:agent", {"xml:id": agent, "type": "person"})
            ET.SubElement(node, "ttm:name", type="full").text = name
    if doc["regions"]:
        layout = ET.SubElement(head, "layout")
        for name, (x, y, w, h) in doc["regions"].items():
            ET.SubElement(layout, "region", {"xml:id": "region-" + name, "tts:origin": f"{x}% {y}%",
                                             "tts:extent": f"{w}% {h}%"})
    div = ET.SubElement(ET.SubElement(root, "body"), "div")
    for row in doc["rows"]:
        p = ET.SubElement(div, "p", begin=f"{row['start']}t", end=f"{row['end']}t")
        if row["region"]:
            p.set("region", "region-" + row["region"])
        if row["speaker"]:
            p.set("ttm:agent", agents[row["speaker"]])
        if row["language"]:
            p.set("xml:lang", row["language"])
        # TTML child offsets are relative to the parent paragraph.
        cursor = 0
        for pos, token, a, b in [*row["words"], (len(row["text"]), "", 0, 0)]:
            for i, segment in enumerate(row["text"][cursor:pos].split("\n")):
                if i:
                    ET.SubElement(p, "br")
                if len(p):
                    p[-1].tail = segment
                else:
                    p.text = segment
            if token:
                ET.SubElement(p, "span", begin=f"{a-row['start']}t", end=f"{b-row['start']}t").text = token
            cursor = pos + len(token)
    # Keep mixed content in each paragraph untouched.
    for parent in (root, head, div):
        parent.text = "\n"
        for child in parent:
            child.tail = "\n"
    return ET.tostring(root, encoding="unicode") + "\n"


def encode(doc):
    if doc["fmt"] == "ttml":
        return _ttml(doc)
    vtt = doc["fmt"] == "vtt"
    blocks = ["WEBVTT"] if vtt else []
    if vtt:
        for name, (x, y, w, _) in doc["regions"].items():
            lines = max([1] + [r["text"].count("\n")+1 for r in doc["rows"] if r["region"] == name])
            blocks.append(f"REGION\nid:{name}\nwidth:{w}%\nlines:{lines}\n"
                          f"regionanchor:0%,0%\nviewportanchor:{x}%,{y}%")
    sep = "." if vtt else ","
    for i, row in enumerate(doc["rows"], 1):
        setting = f" region:{row['region']}" if vtt and row["region"] else ""
        text = _vtt(row) if vtt else "\n".join(_escape(_clean_text(t), "srt") for t in row["text"].split("\n"))
        blocks.append(f"{i}\n{_timestamp(row['start'], sep)} --> {_timestamp(row['end'], sep)}{setting}\n{text}")
    return "\n\n".join(blocks) + "\n"


def _ticks(value):
    if not re.fullmatch(r"\d+t", value):
        raise ValueError("Expected TTML ticks")
    return int(value[:-1])


def _ms(stamp):
    h, m, s, ms = map(int, re.split("[:,.]", stamp))
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def _read_xml(content, doc):
    root = ET.fromstring(content)
    if int(root.get(PARAM + "tickRate")) != doc["rate"]:
        raise ValueError("Changed TTML clock")
    agents = {n.get(XML + "id"): n.findtext(META + "name") for n in root.iter(META + "agent")}
    boxes = {n.get(XML + "id").removeprefix("region-"):
             [float(v.rstrip("%")) for k in ("origin", "extent") for v in n.get(STYLE+k).split()]
             for n in root.iter("{" + TT + "}region")}
    if boxes != doc["regions"]:
        raise ValueError("TTML region mismatch")
    for p in root.iter("{" + TT + "}p"):
        start = _ticks(p.get("begin"))
        text, words = p.text or "", []
        for child in p:
            if child.tag == "{" + TT + "}br":
                text += "\n"
            else:
                words.append((len(text), child.text, start + _ticks(child.get("begin")),
                              start + _ticks(child.get("end"))))
                text += child.text
            text += child.tail or ""
        yield dict(start=start, end=_ticks(p.get("end")), text=text, words=words,
                   speaker=agents.get(p.get(META + "agent"), ""), language=p.get(XML + "lang", ""),
                   region=p.get("region", "").removeprefix("region-"))


def _read_text(content, doc):
    vtt = doc["fmt"] == "vtt"
    blocks = content.rstrip("\n").split("\n\n")
    if vtt:
        if blocks.pop(0) != "WEBVTT":
            raise ValueError("WebVTT header mismatch")
        for name, (x, y, w, _) in doc["regions"].items():
            region, *lines = blocks.pop(0).split("\n")
            fields = dict(line.split(":", 1) for line in lines)
            if (region != "REGION" or fields.get("id") != name or fields.get("width") != f"{w}%"
                    or fields.get("regionanchor") != "0%,0%" or fields.get("viewportanchor") != f"{x}%,{y}%"):
                raise ValueError("WebVTT region mismatch")
    for block in blocks:
        _, timing, payload = block.split("\n", 2)
        start, end = timing.split(" --> ")
        end, _, region = end.partition(" region:")
        row = dict(start=_ms(start), end=_ms(end))
        if vtt:
            row["region"] = region
            for tag, key in (("v", "speaker"), ("lang", "language")):
                row[key] = ""
                if payload.startswith(f"<{tag} "):
                    head, _, payload = payload.partition(">")
                    row[key] = unescape(head[len(tag)+2:])
                    payload = payload.removesuffix(f"</{tag}>")
            parts = re.split(r"<(\d{2,}:\d\d:\d\d\.\d{3})>", payload)
            text = unescape(parts[0])
            row["starts"] = []
            for stamp, tail in zip(parts[1::2], parts[2::2]):
                row["starts"].append((len(text), _ms(stamp)))
                text += unescape(tail)
            row["text"] = text
        else:
            row["text"] = payload
        yield row


def verify(doc, content):
    """Read back cue edges and representable word times in the source clock."""
    fmt, rate = doc["fmt"], doc["rate"]
    parsed = _read_xml(content, doc) if fmt == "ttml" else _read_text(content, doc)
    times, errors, edges = iter(doc["times"]), [], []
    for actual, row in zip(parsed, doc["rows"], strict=True):
        expected = dict(row)
        words = expected.pop("words")
        if fmt == "ttml":
            expected["words"] = words
        elif fmt == "vtt":
            expected["starts"] = [(pos, a) for pos, _, a, _ in words if a > row["start"]]
        else:
            expected = {k: row[k] for k in ("start", "end")}
            expected["text"] = "\n".join(_escape(_clean_text(t), "srt") for t in row["text"].split("\n"))
        if expected != actual:
            raise ValueError("Caption readback mismatch")
        edges.append([actual["start"], actual["end"]])
        for tick in edges[-1]:
            errors.append(abs(Fraction(tick, rate) - next(times)))
        for _, _, a, b in words:
            start, end = next(times), next(times)
            if fmt != "srt":
                errors.append(abs(Fraction(a, rate) - start))
            if fmt == "ttml":
                errors.append(abs(Fraction(b, rate) - end))
    worst = max(errors)
    if worst * rate > Fraction(1, 2):
        raise ValueError("Caption drift exceeds half a delivery tick")
    return dict(format=fmt, ticks_per_second=rate, cue_ticks=edges, timestamps_checked=len(errors),
                max_error_ms=float(1000 * worst), max_error_source_units=float(worst/doc["unit"]),
                sidecar_only={"ttml": [], "vtt": ["word ends", "region height"],
                              "srt": ["speaker", "language", "region", "word times"]}[fmt])
