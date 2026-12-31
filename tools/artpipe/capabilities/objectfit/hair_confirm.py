"""A short, local confirmation of the mask-derived hairstyle class."""
import json
from pathlib import Path
import re

from PIL import Image

QUESTION = ('Is the hair tied, in a knot, plaited or loose? How many plaits? '
            'These are different views of one figure. Reply with only JSON '
            '{"kind":"cap|knot|tied|plaited|loose","plaits":0}. '
            'A short hairstyle with no hanging parts is cap. Count distinct plaits once, not once per view.')
MODEL = "qwen3-vl-4b-instruct"
KINDS = {"cap","knot","tied","plaited","loose"}


def parse_answer(text):
    for candidate in re.findall(r"\{[^{}]*\}",text):
        try:
            answer = json.loads(candidate)
        except ValueError:
            continue
        kind,count = answer.get("kind"),answer.get("plaits")
        if kind in KINDS and type(count) is int and 0<=count<=8:
            return {"kind":kind,"plaits":count}
    return None


def worker(request,response,device="cpu"):
    """Run one generation per sheet. The caller chooses the registered device."""
    from capabilities.lookreview.run import local_answers

    paths = json.loads(Path(request).read_text())
    images = []
    for path in paths:
        with Image.open(path) as opened:
            images.append(opened.convert("RGB"))
    replies = []
    for answer in local_answers([(QUESTION,[im]) for im in images],device,max_tokens=45):
        replies.append({"model":MODEL,"raw":answer,"answer":parse_answer(answer)})
        Path(response).write_text(json.dumps(replies,indent=2)+"\n")
