"""Command registration for Artpipe's local store, separate from step contracts."""

from pathlib import Path
import re

import broker_runner
import catalog
import job_queue
from art_store import database, project_path


def queue_id(value):
    """GPU jobs have UUID hex IDs. Saved jobs have small positive SQLite IDs."""
    if re.fullmatch(r"[a-fA-F0-9]{32}", value):
        return value.lower()
    if value.isascii() and value.isdecimal() and 0 < int(value) < 2**63:
        return int(value)
    raise ValueError("Expected a saved job number or GPU queue ID")


def cancel_target(value):
    try:
        return queue_id(value)
    except ValueError:
        import argparse
        import artifacts
        if artifacts.RUN_ID.fullmatch(value):
            raise argparse.ArgumentTypeError(f"{value} is a run. Use ./art cancel {value}") from None
        raise


def register(sub):
    assets = sub.add_parser("catalog", help="index, find and approve reviewed outputs")
    actions = assets.add_subparsers(dest="action", required=True)
    actions.add_parser("index")
    query = actions.add_parser("query")
    for field in ("kind", "goal", "tag", "model"):
        query.add_argument("--" + field)
    query.add_argument("--seed", type=int)
    query.add_argument("--review", choices=catalog.STATES)
    query.add_argument("--date", metavar="YYYY-MM-DD", help="UTC run date")
    query.add_argument("--limit", type=int, default=10)
    actions.add_parser("show").add_argument("id", metavar="RUN/STEP")
    promote = actions.add_parser("promote")
    promote.add_argument("id", metavar="RUN/STEP")
    promote.add_argument("--reviewer", help="required if omitted from the review entry")

    queue = sub.add_parser("queue", help="schedule saved jobs or inspect the shared GPU queue")
    actions = queue.add_subparsers(dest="action")
    broker_runner.add_parser(actions)
    add = actions.add_parser("add")
    add.add_argument("job")
    add.add_argument("--retries", type=int, default=1)
    actions.add_parser("run")
    status = actions.add_parser("status")
    status.add_argument("id", nargs="?", type=queue_id)
    status.add_argument("--limit", type=int, default=10)
    cancel = actions.add_parser("cancel")
    cancel.add_argument("id", type=cancel_target)
    cancel.add_argument("--other-project", action="store_true", help="confirm cancellation outside this checkout by typing the full ticket ID in a local terminal")
    actions.add_parser("retry").add_argument("id", type=int)


def describe():
    return {
        "ok": True, "guide": "docs/artpipe/CATALOG.md",
        "catalog": {"index": "", "query": "--kind --goal --tag --seed --model --review --date --limit",
                    "show": "RUN/STEP", "promote": "RUN/STEP [--reviewer NAME]"},
        "asset": "id kind goal seed model profile brief date tags path sha256 bytes size files warnings "
                 "manifest manifest_sha256 rights defects manual_edits review reviewer review_path "
                 "review_sha256 accepted_at".split(),
        "review": catalog.STATES,
        "review_entry": "reviewed reviewer rights defects manual_edits tags".split(),
        "queue": {"add": "JOB [--retries N]", "run": "", "status": "[ID] [--limit N]",
                  "cancel": "ID [--other-project]", "retry": "NUMBER", "list": "[--all]", "measure": "MODEL"},
        "ids": {"saved": "job number", "gpu": "32 hexadecimal characters"},
        "counts": "queued running succeeded failed cancelled".split(),
        "job": "id job state attempts retries pid stale last history".split(),
        "attempt": "n manifest log exit_code ok duration error".split(),
        "max_retries": job_queue.MAX_RETRIES,
    }


def dispatch(root, args, validate, run, api, *, checkout, locks):
    action = args.action
    if args.command == "catalog":
        with database(root, catalog.SCHEMA) as db:
            if action == "index":
                return catalog.index(root, db)
            if action == "query":
                filters = {field: getattr(args, field) for field in catalog.FILTERS}
                return catalog.query(db, tag=args.tag, limit=args.limit, **filters)
            if action == "show":
                return catalog.show(db, args.id)
            return catalog.promote(root, db, args.id, args.reviewer)

    if action in (None, "list", "measure") or isinstance(getattr(args, "id", None), str):
        return broker_runner.command(args, locks)
    if action == "cancel" and getattr(args, "other_project", False):
        raise ValueError("--other-project requires a full ticket ID. Saved job numbers are local to this checkout.")

    def runner(doc, *, on_start):
        result = run(doc, on_start=on_start, queued_cpu=True)
        return (0 if result["ok"] else 1), result

    import gpu_cards
    folder = gpu_cards.folder(root).relative_to(root)
    if action == "status":
        result = job_queue.read_status(project_path(checkout, folder / "catalog.sqlite3"), args.id, args.limit)
        if args.id is None:
            import broker
            result["shared_queue"] = broker.shared_status(root)
        return result
    with database(checkout, job_queue.SCHEMA, folder=folder) as db:
        if action == "add":
            # Only the saved job can live in the shared runtime. The queue and logs stay local.
            source = root if Path(args.job).is_relative_to(root / "data/artpipe/jobs") else checkout
            return job_queue.add(source, db, args.job, validate, args.retries)
        if action == "cancel":
            return job_queue.cancel(db, args.id)
        if action == "retry":
            return job_queue.retry(db, args.id)
        return job_queue.drain(checkout, db, runner, api, home=root)
