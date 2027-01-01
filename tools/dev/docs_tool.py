"""Documentation maintenance: front matter and size lint, coverage, and stale queue (docs/dev/process/DOCS.md)."""

import argparse
import fnmatch
from functools import lru_cache
import glob
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import os
import re
import shlex
import subprocess
import sys

AUDIENCES = {"dev", "caller"}
CAPS = {"entry": 800, "other": 1500}
LONGER = {"docs/artpipe/RELEASE-1.0.md": 2000}  # one page for all changes, so that nobody looks for a second one
ENTRY = ("docs/dev/README.md", "docs/artpipe/README.md")
EXCLUDED = {"docs/artpipe/LICENSES.md"}  # ledger, not prose
ARCHIVE = "docs/dev/archive/"  # finished pages, kept as written; only its README is checked
# Production caller docs must not carry owner machines, paths, hosts or hardware names.
PRIVACY = [
    ("owner path", re.compile(r"/home/[a-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\Users\\", re.I)),
    ("ip address", re.compile(r"\b(?!127\.0\.0\.1\b)(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("hostname", re.compile(r"\b[\w-]+\.(?:local|lan|internal|home)\b|\bhttps?://(?!127\.0\.0\.1|localhost)[\w.-]*(?:local|lan)\b", re.I)),
    ("gpu product", re.compile(r"\b(?:RTX|GTX|Quadro|Radeon|Tesla|A100|H100|RX \d{4})\b|\b(?:GeForce|Titan)\b", re.I)),
]
EVIDENCE = re.compile(r"^\s*\|.*\b(?:\d{4}-\d{2}-\d{2}|(?=[0-9a-f]*\d)[0-9a-f]{7,40}\b)", re.I)
LINK = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)\s]+)\)")
FENCE = re.compile(r"^\s*(```|~~~)")
# Test commands in code must use the project interpreter ("$PY", docs/dev/README.md#environment);
# a bare python/python3 or pytest picks whatever is on PATH. Path-qualified interpreters and
# other python uses (paths.py, -I, art.py) are left alone.
BARE_TEST = re.compile(r"(?<![\w$/.\-])(?:python3?(?:\.\d+)?\s+-m\s+(?:unittest|pytest)|pytest)\b")

# History phrases: text that contrasts with old behaviour, logs a change or ties a page to one task
# means nothing to a reader who never saw that change. Report-only (warnings), since some hits are
# legitimate; `<!-- history-ok -->` on the line silences it. Code blocks, code spans and front
# matter are skipped.
HISTORY = re.compile(
    r"(?<!\w)(?:no longer|not frozen|no more|any longer|anymore|previously|formerly|originally|"
    r"(?:was|were|been|is now|are now) (?:replaced|renamed|removed|moved|dropped|deprecated|added)|"
    r"renamed (?:from|to)|replaced by|instead of the old|the old (?:behaviou?r|way|name|flag|command)|"
    r"as of|used to|new:|newly|now|recently|since (?:v\d|version|the (?:last|previous) )|"
    r"changed from|(?:earlier|older|previous) (?:versions?|releases?)|back then|we (?:tried|measured)|"
    r"in this (?:change|task|branch|pass))(?!\w)",
    re.I)
HISTORY_OK = "<!-- history-ok -->"
# These patterns look for work identifiers while leaving ordinary layer-round numbers alone.
MONTH = (r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
         r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?")
HISTORY_NAME = re.compile(
    rf"\b(?:20\d{{2}}-\d{{2}}-\d{{2}}|(?:{MONTH})\.?\s+\d{{1,2}},?\s+20\d{{2}}|"
    rf"\d{{1,2}}\s+(?:{MONTH})\.?\s+20\d{{2}}|"
    r"(?:[\w.-]+/)?x\d{1,3}-[a-z][\w-]*|branch (?:named |called )?`[\w./-]+`|"
    r"Artpipe (?:release )?v?\d+\.\d+(?:\.\d+)?|"
    r"(?:round|batch|trial)\s+(?:[A-Z]\d+[a-z]?|\d+[a-z]|\d+\s+of (?:the |this )?(?:audit|rewrite|release)))(?!\w)",
    re.I)
BLIND_REFERENCE = re.compile(
    r"\b(?:see (?:above|below)|(?:as|shown|described|discussed|mentioned) above|the usual way|"
    r"the usual fallback|the owner|the trial|in this one)\b", re.I)
LOCAL_WORDS = ("canary", "shipset", "under-painting", "peel pass")
LOCAL_TERM = re.compile(r"\b(?:" + "|".join(map(re.escape, LOCAL_WORDS)) + r")\b", re.I)
LEGAL_PAGES = EXCLUDED | {"LICENSE", "THIRD_PARTY_NOTICES.md"}
COMMENT = re.compile(r"<!--.*?-->", re.S)
INLINE = re.compile(r"`+[^`]+`+")
LINK_DESTINATION = re.compile(r"(?<=\])\([^)]+\)")
OUTPUT_QUOTE = re.compile(r"^\s*>\s*<!-- output -->\s*$")
# "is used to build" is a plain use, not history.
USED_TO_PLAIN = re.compile(r"\b(?:is|are|was|were|be|been|being|get|gets|also|often|only|mainly|then|can be|may be)\s+$", re.I)

# Repo paths in code spans, code blocks and `covers` must exist. A path written relative to another
# folder (../x, $D/repo/x) is not matched. Placeholder segments (<kind>, NAME, ...) and `**` stop
# the check at their parent folder; another glob must match at least one file.
REPO_PATH = re.compile(r"(?<![\w./$~-])((?:tools|eval|docs|workflows)/[\w./*<>{}\[\]-]*)")
PLACEHOLDER = re.compile(r"[<>{}\[\]]|^\.\.\.?$|^[A-Z][A-Z0-9_]*(?:\.\w+)?$")
# `./art COMMAND ... --flag` (or `python art.py ...`) in code: COMMAND and every long flag must be
# accepted by the parser tools/artpipe/main.py builds. Placeholder or upper-case words are skipped.
ART_CALL = re.compile(r"(?<![\w/.-])(?:\./art|art\.py)(?![\w.-])")
ART_STOP = re.compile(r"&&|\|\||[|;#>`)]|\s<\s|\s2>")
DUMP_PARSER = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
from docs_tool import parser_tree
sys.path.insert(0, sys.argv[1] + "/tools/artpipe")
import main
class Got(Exception):
    pass
def grab(self, *args, **kwargs):
    raise Got(self)
main.Parser.parse_args = grab
try:
    main.main()
except Got as got:
    parser = got.args[0]
    print(json.dumps({**parser_tree(parser), "description": parser.description}))
"""

# AGENTS.md hard rules that docs keep restating. A page whose wording matches a rule's trigger must
# carry the rule's sentence verbatim (whitespace-insensitive), so a trim cannot reword it. Each
# sentence must still be in AGENTS.md, or this list is stale.
HARD_RULES = [
    (re.compile(r"\bnever commit\b|\badd (?:a )?remotes?\b", re.I), "Never commit models, outputs or secrets, add a remote or push."),
    (re.compile(r"\bclear\b[^.]*\bjobs?\b", re.I), "Never clear another job."),
    (re.compile(r"\bpreserve\b[^.]*\btakes\b", re.I), "Preserve sources and accepted takes."),
]
# Sentences that must stay on a page whether or not a trigger fires.
REQUIRED_SENTENCES = {
    "docs/dev/README.md": [sentence for _, sentence in HARD_RULES],
    "docs/dev/process/DOCS.md": ["Nothing in `docs/artpipe/` names owner machines, paths, hostnames, IP addresses, "
                                 "GPU products or named characters."],
}

# An owner rule quoted in a doc carries POLICY_MARKER at the end of its line. Such a line has to stay
# word for word from the merge-base with main, so a page cannot quietly reword or drop it; moving the
# line inside its own page is not a change. A commit whose message carries POLICY_ESCAPE is the
# owner's approval, and it covers the pages that commit touches.
POLICY_MARKER = "<!-- policy -->"
POLICY_ESCAPE = "policy-change: owner-approved"
POLICY_PAGES = ("AGENTS.md", "docs/dev", "docs/artpipe")  # the pages the lint reads (doc_files), nothing else


def parse(text):
    """Return (meta, body) or (None, text) when no front matter is present."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return None, text
    for end in range(1, len(lines)):
        if lines[end].strip() == "---":
            meta = {}
            for line in lines[1:end]:
                line = re.sub(r"\s+#.*$", "", line)
                key, sep, value = line.partition(":")
                if sep and key.strip():
                    meta[key.strip()] = value.strip()
            return meta, "\n".join(lines[end + 1:])
    return None, text


def listy(value):
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    return [item.strip().strip("'\"") for item in value.split(",") if item.strip()]


def words(body):
    """Count prose words; HTML comments (todo and unverified markers) do not count."""
    return len(re.sub(r"<!--.*?-->", " ", body, flags=re.S).split())


def doc_files(root):
    found = []
    for base in ("docs/dev", "docs/artpipe"):
        found += [p.relative_to(root).as_posix() for p in sorted((root / base).rglob("*.md"))]
    return [p for p in found if p not in EXCLUDED and (not p.startswith(ARCHIVE) or p == ARCHIVE + "README.md")]


def is_dev_design_or_research(rel):
    return rel.startswith(("docs/dev/design/", "docs/dev/research/"))


def anchors(path):
    """Heading slugs and explicit ids of one page."""
    text = re.sub(r"^(```|~~~).*?^\1", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    slugs = {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"^#+ (.+?)\s*$", text, re.M)}
    return slugs | set(re.findall(r"<a (?:id|name)=\"([^\"]+)\"", text))


def resolve_link(folder, name):
    return folder.joinpath(name).resolve()


def link_problems(root, rel, body, *, resolve=resolve_link, headings=anchors):
    """A link needs its file and its heading. The archive is linked only from itself, and callers use ./art licenses."""
    out = []
    fenced = False
    for number, line in enumerate(body.split("\n"), 1):
        if FENCE.match(line):
            fenced = not fenced
        if fenced:
            continue
        for target in LINK.findall(re.sub(r"`[^`]*`", "", line)):
            if re.match(r"[a-z][a-z0-9+.-]*:", target):
                continue
            path, _, anchor = target.partition("#")
            page = resolve((root / rel).parent, path) if path else root / rel
            if not page.exists():
                out.append(f"{rel}: link target missing: {target} (line {number})")
                continue
            if anchor and page.suffix == ".md" and anchor not in headings(page):
                out.append(f"{rel}: no heading for link: {target} (line {number})")
            if ARCHIVE.rstrip("/") in page.as_posix() and not rel.startswith(ARCHIVE):
                out.append(f"{rel}: links to the archive: {target} (line {number})")
            if page.name == "LICENSES.md" and rel.startswith("docs/artpipe/") and "<!-- policy -->" not in line:
                out.append(f"{rel}: sends callers to LICENSES.md; name ./art licenses or ./art models (line {number})")
    return out


def code_lines(body):
    """Yield (line number, code text) for fenced block lines and inline code spans."""
    fenced = False
    for number, line in enumerate(body.split("\n"), 1):
        if FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            yield number, line
        else:
            for span in re.findall(r"`([^`]+)`", line):
                yield number, span


def test_command_problems(rel, body):
    out = []
    for number, code in code_lines(body):
        for match in BARE_TEST.finditer(code):
            out.append(f"{rel}: bare test command '{match.group(0)}' (line {number}); "
                       f"use the \"$PY\" -m unittest form in docs/dev/README.md#environment")
    return out


def path_exists(root, path):
    parts = path.rstrip("/").split("/")
    cut = next((i for i, part in enumerate(parts) if PLACEHOLDER.search(part) or "**" in part), len(parts))
    probe = "/".join(parts[:cut])
    if "*" in probe or "?" in probe:
        return bool(glob.glob(str(Path(root) / probe)))
    if (Path(root) / probe).exists():
        return True
    # A git-ignored path is a runtime product (scratch, reports), not a repo file. Only a checkout
    # of its own may excuse one: a root inside another folder must not read that folder's rules.
    try:
        top = git(root, "rev-parse", "--show-toplevel")
    except OSError:
        return False
    if top.returncode or Path(top.stdout.strip()).resolve() != Path(root).resolve():
        return False
    return git(root, "check-ignore", "-q", "--no-index", probe).returncode == 0


def path_problems(root, rel, meta, body, *, exists=path_exists):
    out = []
    for item in listy(meta.get("covers", "")) if meta else []:
        if REPO_PATH.fullmatch(item) and not exists(root, item):
            out.append(f"{rel}: covers path does not exist: {item}")
    for number, code in code_lines(body):
        for match in REPO_PATH.finditer(code):
            path = match.group(1).rstrip(".,:;")
            if not exists(root, path):
                out.append(f"{rel}: path does not exist: {path} (line {number})")
    return out


def parser_tree(parser):
    flags = sorted(s for a in parser._actions for s in a.option_strings)
    subs = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            subs.update({name: parser_tree(child) for name, child in action.choices.items()})
    return {"flags": flags, "subs": subs}


def art_parser(root):
    """The ./art argument tree from main.py's own parser, or None when this checkout has none."""
    source = Path(root) / "tools/artpipe/main.py"
    if not source.is_file():
        return None
    loaded = sys.modules.get("main")
    if (getattr(loaded, "build_parser", None) and
            Path(loaded.__file__).resolve() == source.resolve()):
        parser = loaded.build_parser()
        return {**parser_tree(parser), "description": parser.description}
    done = subprocess.run([sys.executable, "-I", "-B", "-c", DUMP_PARSER, str(root), str(Path(__file__).parent)], cwd=root,
                          capture_output=True, text=True, check=False)
    if done.returncode or not done.stdout.strip():
        raise RuntimeError(f"cannot read the ./art parser: {done.stderr.strip()[-300:]}")
    return json.loads(done.stdout)


def art_words(rest):
    rest = ART_STOP.split(rest, 1)[0]
    try:
        return shlex.split(rest)
    except ValueError:
        return rest.split()


def flag_problems(rel, body, tree):
    out = []
    for number, code in code_lines(body):
        for match in ART_CALL.finditer(code):
            words = art_words(code[match.end():])
            if not words or not re.fullmatch(r"[a-z][a-z0-9_-]*", words[0]):
                continue
            if words[0] not in tree["subs"]:
                out.append(f"{rel}: ./art has no command '{words[0]}' (line {number})")
                continue
            node, name = tree["subs"][words[0]], words[0]
            for word in words[1:]:
                if word in node["subs"]:
                    node, name = node["subs"][word], f"{name} {word}"
                elif word.startswith("--") and len(word) > 2:
                    flag = word.split("=", 1)[0]
                    if re.fullmatch(r"--[a-z0-9][a-z0-9-]*", flag) and flag not in node["flags"]:
                        out.append(f"{rel}: ./art {name} does not accept {flag} (line {number})")
    return out


def flat(text):
    return " ".join(text.split())


def rule_problems(rel, text):
    page = flat(text)
    restated = [sentence for trigger, sentence in HARD_RULES if trigger.search(page) and sentence not in page]
    out = [f"{rel}: restates an AGENTS.md hard rule without its exact sentence: {s!r}" for s in restated]
    out += [f"{rel}: lacks the required sentence: {s!r}" for s in REQUIRED_SENTENCES.get(rel, ())
            if s not in page and s not in restated]
    return out


def agents_problems(root):
    agents = Path(root) / "AGENTS.md"
    if not agents.is_file():
        return []
    text = flat(agents.read_text(encoding="utf-8"))
    return [f"tools/dev/docs_tool.py: HARD_RULES sentence no longer in AGENTS.md: {sentence!r}"
            for _, sentence in HARD_RULES if sentence not in text]


def policy_lines(text):
    """The protected lines of a page: each line that ends with the policy marker, trailing space dropped."""
    return [line.rstrip() for line in text.split("\n") if line.rstrip().endswith(POLICY_MARKER)]


def policy_base(root):
    """The merge-base of HEAD and main, or (None, why) when Git, this checkout or main is unavailable."""
    try:
        top = git(root, "rev-parse", "--show-toplevel")
    except OSError:
        return None, "git is unavailable"
    # A root inside another checkout (a test folder, an unpacked copy) must not read that checkout's main.
    if top.returncode or Path(top.stdout.strip()).resolve() != Path(root).resolve():
        return None, "the root is not the top of a Git checkout"
    done = git(root, "merge-base", "HEAD", "main")
    if done.returncode:
        return None, f"no merge-base with main: {flat(done.stderr) or 'git failed'}"
    return done.stdout.strip(), ""


def base_policy_lines(root, base):
    """{page: [protected line, ...]} on the merge-base tree, read with one `git grep` over that tree.
    Raises RuntimeError when Git cannot read it (exit 1 only means no marked line)."""
    done = git(root, "grep", "-F", "-e", POLICY_MARKER, base, "--", *POLICY_PAGES)
    if done.returncode not in (0, 1):
        raise RuntimeError(f"git grep on {base} failed: {flat(done.stderr)}")
    out = {}
    for row in done.stdout.splitlines():
        _, _, rest = row.partition(":")  # Git prefixes every row with the revision it read.
        page, _, line = rest.partition(":")
        if page.endswith(".md") and line.rstrip().endswith(POLICY_MARKER):
            out.setdefault(page, []).append(line.rstrip())
    return out


def policy_approvals(root, base):
    """(pages, commits) between the merge-base and HEAD whose message carries POLICY_ESCAPE."""
    log = git(root, "log", "--format=%H%x1f%B%x1e", "--fixed-strings", f"--grep={POLICY_ESCAPE}", f"{base}..HEAD")
    if log.returncode:
        raise RuntimeError(f"git log {base}..HEAD failed: {flat(log.stderr)}")
    commits, pages = [], set()
    for record in log.stdout.split("\x1e"):
        sha, _, message = record.partition("\x1f")
        sha = sha.strip()  # every record after the first starts with the newline git prints after %x1e
        if sha and POLICY_ESCAPE in message:
            commits.append(sha)
            # -m --first-parent lists what a merge brought in, which the default combined diff can miss.
            pages.update(path for path in git(root, "show", "--name-only", "--format=", "-m", "--first-parent",
                                               sha).stdout.splitlines() if path)
    return pages, commits


def policy_problems(root):
    """(problems, status) for protected lines the merge-base with main carried that a page no longer has."""
    import difflib  # only for the hint on a failure
    base, why = policy_base(root)
    if base is None:
        return [], {"skipped": why, "base": "", "protected_lines": 0, "approved_commits": []}
    old = base_policy_lines(root, base)
    approved, commits = policy_approvals(root, base)
    problems = []
    for page in sorted(old):
        path = Path(root) / page
        current = policy_lines(path.read_text(encoding="utf-8")) if path.is_file() else []
        kept = [flat(line) for line in current]
        for line in old[page]:
            if page in approved or flat(line) in kept:
                continue
            closest = difflib.get_close_matches(line, current, n=1, cutoff=0.6)
            hint = f" (closest line: {closest[0]!r})" if closest else " (no similar line in the page)"
            problems.append(f"{page}: policy_changed: the protected policy line differs from the merge-base with "
                            f"main: {line!r}{hint}; a commit whose message carries {POLICY_ESCAPE} allows it")
    return problems, {"skipped": "", "base": base, "protected_lines": sum(len(lines) for lines in old.values()),
                      "approved_commits": commits}


def blank(match):
    return re.sub(r"[^\n]", " ", match.group())


def prose_lines(rel, text):
    """Yield source line numbers, prose with inline literals, and the history opt-out."""
    if rel in LEGAL_PAGES or re.fullmatch(r"licen[cs]e(?:[.-].+)?", Path(rel).name, re.I):
        return
    lines = text.split("\n")
    start = 0
    if lines and lines[0].strip() == "---":
        start = next((i + 1 for i, line in enumerate(lines[1:], 1) if line.strip() == "---"), 0)
    stripped = COMMENT.sub(blank, text).split("\n")
    fence = ""
    output = False
    for index in range(start, len(lines)):
        line = stripped[index]
        if OUTPUT_QUOTE.fullmatch(lines[index]):
            output = True
            continue
        if not line.lstrip().startswith(">"):
            output = False
        if output:
            continue
        marker = re.match(r"^\s*>?\s*(`{3,}|~{3,})(.*)$", line)
        if marker and not fence:
            fence = marker[1]
            continue
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        yield index + 1, LINK_DESTINATION.sub(blank, line), HISTORY_OK in lines[index]


def style_warnings(rel, text):
    """Return history and blind-reference warnings with the source line of each hit."""
    history, references, defined = [], [], set()
    for number, line, skip in prose_lines(rel, text):
        prose = INLINE.sub(blank, line)
        if not skip:
            for hit in HISTORY.finditer(prose):
                if hit.group().lower() == "used to" and USED_TO_PLAIN.search(prose[:hit.start()]):
                    continue
                history.append(f"{rel}:{number}: {hit.group().lower()}")
            history.extend(f"{rel}:{number}: {hit.group()}" for hit in HISTORY_NAME.finditer(line))
        references.extend(f"{rel}:{number}: {hit.group().lower()}" for hit in BLIND_REFERENCE.finditer(prose))
        for hit in LOCAL_TERM.finditer(prose):
            name = hit.group().lower()
            gloss = re.match(r"\s*(?:(?:means|is|are)\s+\w|[(]\w|[:—]\s+\w)", prose[hit.end():], re.I)
            if gloss:
                defined.add(name)
            elif name not in defined:
                references.append(f"{rel}:{number}: unexplained {name}")
    return history, references


def history_warnings(rel, text):
    return style_warnings(rel, text)[0]


# `--history-report` with no PATH (or `-`): the report goes into the JSON result instead of a file.
STDOUT = "-"


def history_report(warnings):
    """Markdown hit list grouped by page: line number and phrase."""
    pages = {}
    for warning in warnings:
        rel, number, phrase = warning.split(":", 2)
        pages.setdefault(rel, []).append((int(number), phrase.strip()))
    lines = ["# History phrase hits", "", f"{len(warnings)} hits on {len(pages)} pages. Report only: fix a hit by stating what is "
             "true now, or add `<!-- history-ok -->` to a line where the phrase is legitimate.", ""]
    for rel in sorted(pages):
        lines += [f"## {rel}", ""] + [f"- line {number}: {phrase}" for number, phrase in pages[rel]] + [""]
    return "\n".join(lines)


def history_files(root, *, docs=None):
    root = Path(root)
    extra = ("AGENTS.md", "README.md", "comfyui.changes.md", "eval/**/*.md", "workflows/**/*.md",
             "tools/artpipe/capabilities/*/README.md", "tools/dev/showcase/README.md")
    return (doc_files(root) if docs is None else docs) + sorted({path.relative_to(root).as_posix() for pattern in extra
                                    for path in root.glob(pattern) if path.is_file()})


# A history report is a scratch product, never a page. A reader who takes the report path for the page
# to check must not lose that page, so a path that names a page, or a file Git already tracks, is
# refused and nothing is written there. A relative PATH is read against the caller's directory: `art-dev`
# changes into the checkout, so it passes the directory it was run from as ARTPIPE_CALLER_CWD.
def report_target(root, report, cwd=None):
    """Where PATH lands, and why it may not be written there (None when writing there is safe)."""
    root = Path(root)
    target = Path(report).expanduser()
    if not target.is_absolute():
        target = Path(cwd or os.environ.get("ARTPIPE_CALLER_CWD") or os.getcwd()) / target
    try:
        rel = target.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return target, None  # outside the checkout: no page of ours to protect
    if rel == "AGENTS.md" or rel == "docs" or rel.startswith("docs/"):
        return target, (f"refusing to write the history report to {rel}: that is a page, not a report; "
                        "run --history-report with no PATH to get it in the JSON, or name a new file")
    if target.is_file() and git(root, "ls-files", "--error-unmatch", "--", rel).returncode == 0:
        return target, (f"refusing to write the history report to {rel}: Git already tracks it; "
                        "run --history-report with no PATH to get it in the JSON, or name a new file")
    return target, None


GAME_PURPOSE = re.compile(
    r"\b(?:games?[- ](?:assets?|art|development|production|graphics|tools?)|"
    r"(?:for|made for|aimed at)\s+(?:video\s+)?games?\b)", re.I,
)


def purpose_problems(root, help_description):
    openings = {"./art --help": help_description or ""}
    for rel in ("README.md", "AGENTS.md", "docs/artpipe/README.md"):
        path = root / rel
        if path.is_file():
            _, body = parse(path.read_text(encoding="utf-8"))
            openings[rel] = re.split(r"^##\s", body, maxsplit=1, flags=re.M)[0]
    return [f"{rel}: opening must describe Artpipe's project-wide purpose"
            for rel, intro in openings.items() if GAME_PURPOSE.search(intro)]


def capability_rule_problems(root):
    if not (root / "tools/artpipe/capabilities").is_dir():
        return []
    path = Path(__file__).resolve().parents[1] / "artpipe/doc_rules.py"
    spec = spec_from_file_location("doc_rules", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.lint(root)


def lint(root, *, parser=None):
    root = Path(root)
    problems, unmigrated, warnings, references = [], [], [], []
    docs = doc_files(root)
    read = lru_cache(maxsize=None)(lambda rel: (root / rel).read_text(encoding="utf-8"))
    headings = lru_cache(maxsize=None)(anchors)
    resolve = lru_cache(maxsize=None)(resolve_link)
    exists = lru_cache(maxsize=None)(path_exists)
    for rel in history_files(root, docs=docs):
        text = read(rel)
        history, blind = style_warnings(rel, text)
        warnings += history
        references += blind
    tree = parser_tree(parser) if parser is not None else art_parser(root)
    description = parser.description if parser is not None else (tree or {}).get("description")
    problems += purpose_problems(root, description)
    problems += agents_problems(root)
    problems += capability_rule_problems(root)
    changed, status = policy_problems(root)
    problems += changed
    for rel in docs:
        text = read(rel)
        meta, body = parse(text)
        problems += test_command_problems(rel, body)
        problems += path_problems(root, rel, meta, body, exists=exists)
        problems += rule_problems(rel, text)
        if tree is not None:
            problems += flag_problems(rel, body, tree)
        if meta is None:
            unmigrated.append(rel)
            continue
        if meta.get("audience") not in AUDIENCES:
            problems.append(f"{rel}: audience must be dev or caller")
        elif (meta["audience"] == "caller") != rel.startswith("docs/artpipe/"):
            problems.append(f"{rel}: audience {meta['audience']} does not match its tree")
        for key in ("covers", "verified"):
            if key not in meta:
                problems.append(f"{rel}: front matter lacks {key}")
        if not re.search(r"^# \S", body, re.M):
            problems.append(f"{rel}: missing title")
        if not re.search(r"^Read when: \S", body, re.M):
            problems.append(f"{rel}: missing 'Read when:' line")
        count, cap = words(body), LONGER.get(rel) or CAPS["entry" if rel in ENTRY else "other"]
        if count > cap:
            problems.append(f"{rel}: {count} words exceeds the {cap} cap")
        problems += link_problems(root, rel, body, resolve=resolve, headings=headings)
        if rel.startswith("docs/artpipe/"):
            for number, line in enumerate(body.split("\n"), 1):
                for label, pattern in PRIVACY:
                    if pattern.search(line):
                        problems.append(f"{rel}: {label} in caller doc (line {number})")
        if not is_dev_design_or_research(rel):
            for number, line in enumerate(body.split("\n"), 1):
                if EVIDENCE.match(line):
                    problems.append(f"{rel}: evidence-style table row with a date or hash (line {number})")
    return {"ok": not problems, "checked": len(docs) - len(unmigrated),
            "unmigrated": len(unmigrated), "unmigrated_files": unmigrated, "problems": problems,
            "warnings": warnings, "blind_references": references, "policy": status}


def covers_of(root, rels):
    """Map doc path to its covers globs."""
    out = {}
    for rel in rels:
        meta, _ = parse((Path(root) / rel).read_text(encoding="utf-8"))
        if meta and "covers" in meta:
            out[rel] = listy(meta["covers"])
    return out


def covered(path, globs):
    for pattern in globs:
        pattern = pattern.rstrip("/")
        if fnmatch.fnmatchcase(path, pattern) or path.startswith(pattern + "/"):
            return True
        if "**" in pattern and fnmatch.fnmatchcase(path, pattern.replace("**/", "*").replace("**", "*")):
            return True
    return False


def modules(root):
    found = []
    for base in ("tools/artpipe", "tools/dev"):
        for path in sorted((Path(root) / base).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if "/__pycache__/" not in rel and not path.name.startswith("test_"):
                found.append(rel)
    return found


def run_art(root, *args):
    """Ask the checkout's own CLI (about 0.3 s each); None when it cannot answer."""
    if not (root / "art.py").is_file():
        return None
    done = subprocess.run([sys.executable, str(root / "art.py"), *args], cwd=root, capture_output=True, text=True, check=False)
    return done.stdout if done.returncode == 0 else None


def command_names(root):
    """`./art` subcommands and route goals, from the CLI itself, else from source text."""
    root = Path(root)
    names = set()
    helped = run_art(root, "--help")
    listed, routed = run_art(root, "list"), run_art(root, "route", "--full")
    if helped and listed and routed:
        names.update(c for c in re.search(r"\{([a-z0-9_,-]+)\}", helped).group(1).split(","))
        for group in (*json.loads(listed)["kinds"].values(), *json.loads(routed)["blocks"].values()):
            names.update(group)
    elif (root / "tools/artpipe/main.py").is_file():
        main = (root / "tools/artpipe/main.py").read_text(encoding="utf-8")
        names.update(re.findall(r"add_parser\(\s*[\"']([a-z0-9_-]+)[\"']", main))
    return sorted(names)


def coverage(root):
    root = Path(root)
    rels = doc_files(root)
    maps = {rel: g for rel, g in covers_of(root, rels).items() if rel.startswith("docs/dev/map/")}
    globs = [g for gs in maps.values() for g in gs]
    uncovered = [m for m in modules(root) if not covered(m, globs)]
    caller = "\n".join((root / rel).read_text(encoding="utf-8") for rel in rels if rel.startswith("docs/artpipe/"))
    unmentioned = [c for c in command_names(root) if not re.search(rf"(?<![\w-]){re.escape(c)}(?![\w-])", caller)]
    return {"ok": True, "map_docs": len(maps), "modules": len(modules(root)),
            "uncovered_modules": uncovered, "unmentioned_commands": unmentioned}


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


def stale(root):
    root = Path(root)
    rels = doc_files(root)
    queue, skipped = [], []
    for rel, globs in covers_of(root, rels).items():
        meta, _ = parse((root / rel).read_text(encoding="utf-8"))
        commit = meta.get("verified", "")
        if not re.fullmatch(r"[0-9a-f]{7,40}", commit) or git(root, "cat-file", "-e", commit + "^{commit}").returncode:
            skipped.append(rel)
            continue
        # Git pathspecs are not name prefixes: a glob narrows to its parent folder, then covered() filters.
        paths = [(g.split("*", 1)[0].rsplit("/", 1)[0] if "*" in g else g.rstrip("/")) or "." for g in globs]
        shown = git(root, "diff", "--numstat", commit, "HEAD", "--", *paths)
        changed = {}
        for line in shown.stdout.splitlines():
            added, removed, path = line.split("\t", 2)
            if covered(path, globs):
                changed[path] = (int(added) if added.isdigit() else 0) + (int(removed) if removed.isdigit() else 0)
        if changed:
            queue.append({"doc": rel, "lines_changed": sum(changed.values()), "files": sorted(changed)})
    queue.sort(key=lambda row: (-row["lines_changed"], row["doc"]))
    return {"ok": True, "stale": queue, "no_verified_commit": skipped}


def command(args, root, cwd=None):
    report = getattr(args, "history_report", None)
    if not (args.lint or args.coverage or args.stale or report is not None):
        return None
    out = {"ok": True}
    if report is not None:
        found = lint(root)["warnings"]
        if report == STDOUT:
            # stdout carries exactly one JSON object (`dev_main.cli`), so the markdown travels inside it.
            out["history_report"] = {"hits": len(found), "markdown": history_report(found)}
        else:
            target, refusal = report_target(root, report, cwd)
            if refusal:
                out.update({"ok": False, "error": refusal,
                            "history_report": {"path": str(target), "hits": len(found), "written": False}})
                return out
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(history_report(found), encoding="utf-8")
            out["history_report"] = {"path": str(target), "hits": len(found)}
    if args.lint:
        out["lint"] = lint(root)
        out["ok"] = out["ok"] and out["lint"]["ok"]
    if args.coverage:
        out["coverage"] = coverage(root)
    if args.stale:
        out["stale"] = stale(root)
    return out
