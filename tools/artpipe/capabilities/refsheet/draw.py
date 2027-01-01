"""Run one resumable drawing through the normal Artpipe queue."""

import json
import os
from pathlib import Path
import shlex
import subprocess
from paths import cli_command, code_root

ORDER = (0, 180, 90, 270, 45, 135, 225, 315)
POSE = [
    (50, 14),
    (50, 21),
    (40, 22),
    (28, 35),
    (17, 46),
    (60, 22),
    (72, 35),
    (83, 46),
    (44, 48),
    (43, 70),
    (42, 91),
    (56, 48),
    (57, 70),
    (58, 91),
    (48, 13),
    (52, 13),
    (45, 14),
    (55, 14),
]
TURN = {
    0: "exact front, looking directly into the camera",
    180: "directly from behind, looking straight away, back of the head, backs of both heels and the back of the clothing",
    90: "strict left profile, facing the LEFT edge of the image. The left side of the face and left arm alone are visible. The near foot hides the far foot",
    270: "strict right profile, facing the RIGHT edge of the image. The right side of the face and right arm alone are visible. The near foot hides the far foot",
    45: "front three-quarter view turned 45 degrees towards the LEFT edge, their left cheek and the front visible",
    315: "front three-quarter view turned 45 degrees towards the RIGHT edge, their right cheek and the front visible",
    135: "rear three-quarter view, facing away and towards the LEFT edge, their back and left shoulder visible",
    225: "rear three-quarter view, facing away and towards the RIGHT edge, their back and right shoulder visible",
}


def job(person, angle, seed, refs, correction="", worn="", flipped=False, *, edit_engine="klein", sampling=None):
    direction = TURN[angle]
    prompt = (
        f"{person['style']}. One fully dressed {person['age']} year old adult. {person['words']} "
        f"Full length {direction}. Standing still with both legs straight, feet slightly apart on the same line, parallel flat soles. "
        "Both arms straight slightly away from the sides in a relaxed low A pose, hands empty. "
        "Entire head and feet inside the picture with generous empty margin. Flat even studio lighting. Uniform light grey seamless ground and background. One figure alone without text. "
        + correction
    )
    step = dict(
        id="view", kind="character", width=832, height=1216, seed=seed, engine=edit_engine or "klein",
        **(sampling or {}),
    )
    if refs:
        step.update(kind="edit", input=str(refs[0]), keep_source=False)
        if len(refs) > 1:
            step["references"] = [str(q) for q in refs[1:]]
        sides = "the side of the picture on which each thing is worn" if flipped else "physical left and right"
        prompt = (
            f"Redraw the very same person from a different camera angle: {direction}. Keep identity, {sides}, clothing, lighting and scale exactly as in image one. Rotate the whole figure as a rigid unit, feet aligned without a stride. "
            + worn
            + prompt
        )
    else:
        step["keypoints"] = [[x / 100, y / 100, 1.0] for x, y in POSE]
    step["prompt"] = prompt
    return {"steps": [step]}


def cutting(drawing, *, cutout_engine=None):
    """Artpipe's own cut-out. Uses caller's `cutout_engine` or cutout's default engine."""
    return {"steps": [dict(id="view", kind="cutout", input=str(drawing),
                           **({"engine": cutout_engine} if cutout_engine else {}))]}


class NotReady(ValueError):
    """Something is not installed or not started. Another seed changes nothing."""


def failed(work, said):
    """The error for a job that did not run: with the command that mends it when there is one."""
    try:
        answer = json.loads(said)
        text, fix = str(answer.get("error") or ""), answer.get("fix_cmd")
    except (ValueError, AttributeError):
        text, fix = said[-300:], None
    if fix:
        return NotReady(f"{text[:200].rstrip('. ')}. Run {fix}, then start this step again")
    return ValueError(f"Drawing failed in {work.name} ({text[:300]})")


def draw(work, spec):
    work.mkdir(parents=True, exist_ok=True)
    path = work / "job.json"
    output = work / "result.json"
    encoded = json.dumps(spec, sort_keys=True)
    if path.exists() and path.read_text() != encoded:
        raise ValueError("The cached drawing has different inputs")
    path.write_text(encoded)
    if not output.is_file():
        cmd = shlex.split(os.environ.get("PEEL_THROUGH", "")) + cli_command(
            "run",
            "--priority",
            "1",
            path.relative_to(code_root),
            root=code_root,
        )
        with (work / "log").open("a") as log:
            done = subprocess.run(
                cmd, cwd=code_root, stdout=subprocess.PIPE, stderr=log, encoding="utf-8"
            )
        if done.returncode:
            raise failed(work, done.stdout)
        result = json.loads(done.stdout)
        if not result.get("ok"):
            raise ValueError(f"Drawing failed in {work.name}")
        output.write_text(done.stdout, encoding="utf-8")
    result = json.loads(output.read_text(encoding="utf-8"))
    return Path(os.environ.get("ARTPIPE_HOME") or code_root) / result["results"]["view"]
