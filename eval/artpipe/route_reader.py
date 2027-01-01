#!/usr/bin/env python3
"""Measure whether a local model can choose a goal from a route menu or catalogue."""
import argparse
import json
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import art_config
import vlm_client

PROMPT = (
    "Choose the single Artpipe goal or kind that best meets the request, using the route listing. "
    "Return only its name. If the listing offers no suitable goal, return NONE."
)


def cases(path):
    """Read plain requests or id|area|request|accepted,goals|condition rows."""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        columns = line.split("|")
        if len(columns) == 5:
            key, _, request, accepted, _ = columns
            yield key, request, ["NONE" if name == "!" else name for name in accepted.split(",")]
        else:
            yield str(number), line, []


def route_menu():
    proc = subprocess.run([str(ROOT / "art"), "route", "an ordinary description of a request"],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    answer = json.loads(proc.stdout)
    if (proc.returncode != 0 or answer.get("ok") is not True
            or answer.get("action") != "choose_first_step" or not answer.get("menu")):
        raise RuntimeError("The checked-out route command did not return the first-step menu.")
    return proc.stdout.strip()


def choose(role, answer, sentence):
    prompt = f"{PROMPT}\n\nRoute listing:\n{answer}\n\nRequest:\n{sentence}\n\nOne goal name or NONE:"
    with vlm_client.use_role(role):
        result = vlm_client.ask_result(prompt, images=(), max_tokens=32, timeout=120,
                                       temperature=0, thinking=False, cache=False)
    if not result["ok"]:
        raise RuntimeError(f"Artpipe role {role} could not complete the request ({result['outcome']}).")
    return result["text"].strip(), result["seconds"], result.get("usage", {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("results", type=Path, help="JSONL file. Existing rows are kept on resume.")
    parser.add_argument("--catalogue", type=Path, help="Use a saved menu or catalogue response.")
    parser.add_argument("--role", choices=("vision", "describe", "judge", "gate"), default="vision",
                        help="An existing Artpipe role for the text endpoint.")
    parser.add_argument("--model", default="qwen4-swift", help="Expected model on that role.")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    answer = args.catalogue.read_text(encoding="utf-8").strip() if args.catalogue else route_menu()
    rows = list(cases(args.requests))
    if args.limit is not None:
        rows = rows[:args.limit]
    completed = {}
    if args.results.exists():
        completed = {row["id"]: row for line in args.results.read_text().splitlines() if (row := json.loads(line))}
    try:
        _, model = vlm_client.endpoint(args.role)
    except art_config.ConfigProblem as exc:
        parser.exit(1, f"{exc}\n")
    except KeyError:
        parser.exit(1, f"Artpipe role {args.role} does not point to a chat endpoint.\n")
    if model != args.model:
        parser.exit(1, f"Artpipe role {args.role} serves {model}, expected {args.model}.\n")
    with args.results.open("a", encoding="utf-8", buffering=1) as output:
        for row_id, sentence, accepted in rows:
            if row_id in completed:
                if completed[row_id]["request"] != sentence:
                    raise ValueError(f"Request {row_id} changed. Use a fresh results file.")
                continue
            try:
                response, seconds, usage = choose(args.role, answer, sentence)
            except (art_config.ConfigProblem, RuntimeError) as exc:
                parser.exit(1, f"{exc}\n")
            first_line = response.splitlines()[0].strip('*`" .') if response else ""
            choice = first_line if re.fullmatch(r"[a-zA-Z][a-zA-Z_0-9]*", first_line) else ""
            row = {"id": row_id, "request": sentence, "accepted": accepted, "choice": choice, "response": response,
                   "right": choice in accepted if accepted else None, "seconds": seconds, "usage": usage}
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            completed[row_id] = row
    judged = [completed[row_id]["right"] for row_id, _, _ in rows if completed[row_id]["right"] is not None]
    if judged:
        print(f"{sum(judged)}/{len(judged)} first choices right")
    else:
        print(f"{len(rows)} choices recorded in {args.results}")


if __name__ == "__main__":
    main()
