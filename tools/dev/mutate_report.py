"""Static survivor triage and test usefulness from saved mutation results."""

import ast
from collections import Counter, defaultdict
from html import escape
import re

import mutate


QUESTION = ("For each survivor, decide whether the edit changes observable behavior. "
            "For a meaningful change, name the existing assertion to strengthen or a test to add.")
DESCRIPTIVE = re.compile(r"\b(help|description|epilog|usage|title|label|message|detail|hint|note|reason)\s*=\s*$")
TUNING = re.compile(r"\b(indent|timeout|width|sleep|ndigits|digits|precision|seconds|retries|limit|poll|interval)"
                    r"\s*=\s*$")
RELEASE = re.compile(r"\.(close|flush|join|shutdown|cleanup|disconnect|release)\(")


def functions(source):
    scopes = []

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                if not isinstance(child, ast.ClassDef):
                    scopes.append((child.lineno, child.end_lineno, name))
                walk(child, name + ".")
            else:
                walk(child, prefix)

    walk(ast.parse(source), "")
    return scopes


def classify(row, before, function, stats, test_names):
    op, original = row["operator"], row["original"]
    if op == "string" and (len(original.strip("'\"").split()) >= 3 or DESCRIPTIVE.search(before)):
        return "likely-equivalent", "descriptive text"
    if op == "number" and (TUNING.search(before) or re.search(r"round\([^()]*,\s*$", before)):
        return "likely-equivalent", "tuning or formatting constant"
    if op == "delete_call" and RELEASE.search(original):
        return "likely-equivalent", "resource cleanup call"
    if function != "<module>":
        survived, judged = stats["survived"], stats["survived"] + stats["killed"] + stats["timeout"]
        if judged >= 2 and survived == judged:
            return "untested path", "every judged mutant in the function survived"
        if function.rsplit(".", 1)[-1] not in test_names and survived * 2 >= judged:
            return "untested path", "the tests do not name the function and at least half its mutants survived"
    return "missing assertion", "the selected tests did not distinguish the edit"


def findings(source, tests, mutants):
    scopes = functions(source)
    test_names = set(re.findall(r"\b\w+\b", tests))
    source_lines = source.splitlines()
    stats, grouped = defaultdict(Counter), defaultdict(list)
    for row in mutants:
        scope = next((name for lo, hi, name in reversed(scopes) if lo <= row["line"] <= hi), "<module>")
        stats[scope][row["status"]] += 1
        if row["status"] == "survived":
            grouped[scope].append(row)
    for scope, rows in grouped.items():
        for row in rows:
            before = source_lines[row["line"] - 1][:row["column"] - 1]
            category, reason = classify(row, before, scope, stats[scope], test_names)
            yield scope, row | {"static_class": category, "static_reason": reason,
                                "diff": "- " + row["original"] + "\n+ " + row["replacement"]}


def usefulness(results):
    observed, killed_anywhere = set(), set()
    lines = ["", "## Per module", ""]
    for _, result in results:
        kills = defaultdict(set)
        for row in result["mutants"]:
            if row["status"] == "killed":
                for case in row["killed_by"]:
                    kills[case].add(row["id"])
        cases = set(result["test_cases"]) | kills.keys()
        observed.update(cases)
        killed_anywhere.update(kills)
        uncovered = set().union(*kills.values())
        cover = []
        while uncovered:
            best = max(sorted(kills), key=lambda case: len(kills[case] & uncovered))
            uncovered.difference_update(kills[best])
            cover.append(best)
        lines += [f"### {result['module']}", "", f"- In greedy cover ({len(cover)})"]
        lines += [f"  - `{name}`" for name in cover]
        for label, names in (("Killed nothing", cases - kills.keys()), ("Redundant under the cover", kills.keys() - set(cover))):
            lines += [f"- {label} ({len(names)})", *[f"  - `{name}`" for name in sorted(names)]]
        lines.append("")
    never = sorted(observed - killed_anywhere)
    return ["# Test usefulness", "",
            "Kills are attributed to cases reported by unittest. The greedy cover repeatedly selects the case "
            "that accounts for the most remaining attributed kills. A redundant case adds no attributed kill "
            "to that module's cover. These results describe the selected tests and sampled mutants.", "",
            "## Cases that killed nothing across scored modules", "",
            f"{len(never)} of {len(observed)} observed cases.", "",
            *[f"- `{case}`" for case in never], *lines]


def generate(root, plan, results, paths):
    scored = [(row, result) for row, result in results if result["score"] is not None]
    unavailable = [(row, result) for row, result in results if result["score"] is None]
    planned = sum("skip" not in row for row in plan["modules"])
    pending = planned - len(results)
    counts, categories = Counter(), Counter()
    tasks, details = [], []
    lines = ["# Mutation survivors", "",
             f"{len(scored)} modules scored, {len(unavailable)} not scorable, {pending} pending.", "",
             "Static categories are triage heuristics: likely-equivalent for descriptive text, tuning or cleanup, "
             "untested path for a cluster of survivors in a function, and missing assertion for the remaining edits.", "",
             "| Module | Group | Score | Sampled / total | Killed | Survived | Timeout | Error |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row, result in scored:
        count = result["counts"]
        counts.update(count)
        lines.append(f"| {row['module']} | {row['group']} | {result['score']} | "
                     f"{count['total']} / {row['mutants_total']} | {count['killed']} | {count['survived']} | "
                     f"{count['timeout']} | {count['error']} |")
        if not result["survivors"]:
            continue
        source = (root / row["module"]).read_text(encoding="utf-8")
        tests = "\n".join((root / test).read_text(encoding="utf-8") for test in result["tests"])
        by_scope = defaultdict(list)
        for scope, mutant in findings(source, tests, result["mutants"]):
            by_scope[scope].append(mutant)
            categories[mutant["static_class"]] += 1
        details.extend([f"### {row['module']}", ""])
        for scope, mutants in by_scope.items():
            details.extend([f"**`{scope}`**", ""])
            for mutant in mutants:
                old = escape(" ".join(mutant["original"].splitlines()))
                new = escape(" ".join(mutant["replacement"].splitlines()))
                details.append(f"- {mutant['id']} line {mutant['line']} ({mutant['operator']}) "
                               f"**{mutant['static_class']}**. {mutant['static_reason']}. "
                               f"<code>{old}</code> → <code>{new}</code>")
            details.append("")
            for offset in range(0, len(mutants), 20):
                chunk = mutants[offset:offset + 20]
                tasks.append({"id": f"{row['module']}#{scope}#{chunk[0]['id']}",
                              "rank": row["rank"], "group": row["group"], "module": row["module"],
                              "function": scope, "tests": result["tests"], "module_score": result["score"],
                              "kind": ("untested-function" if all(m["static_class"] == "untested path" for m in chunk)
                                       else "mixed"),
                              "survivors": chunk})
    if unavailable:
        lines.extend(["", "## Modules without a score", ""])
        for row, result in unavailable:
            reason = result.get("error", "No judged mutants.")
            lines.append(f"- `{row['module']}` — {reason}")
            if cases := result.get("failed_cases"):
                lines.extend(f"  - `{case}`" for case in cases)
            if detail := result.get("detail"):
                lines.extend(["", *["    " + line for line in detail.splitlines()], ""])
    skipped = [row for row in plan["modules"] if "skip" in row]
    if skipped:
        lines.extend(["", "## Modules skipped by the plan", ""])
        lines.extend(f"- `{row['module']}` — {row['skip']}" for row in skipped)
    if details:
        lines.extend(["", "## Survivors by module and function", "", *details])
    tasks.sort(key=lambda task: (task["rank"], task["kind"] == "untested-function", -task["module_score"], task["id"]))
    for order, task in enumerate(tasks, 1):
        task["order"] = order
    mutate.atomic_text(paths["SURVIVORS.md"], "\n".join(lines) + "\n")
    mutate.write_json(paths["triage_queue.json"], {"question": QUESTION, "tasks": tasks})
    mutate.atomic_text(paths["USEFULNESS.md"], "\n".join(usefulness(scored)) + "\n")
    return {"ok": True, "scored": len(scored), "not_scorable": len(unavailable), "pending": pending,
            "counts": dict(counts), "categories": dict(categories), "triage_tasks": len(tasks),
            "out": {name: str(path) for name, path in paths.items()}}
