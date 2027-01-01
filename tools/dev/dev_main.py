"""Developer CLI for Artpipe tests, benches, owner gallery, regression, corpus and the model sweep bench."""

import argparse
import json
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (_HERE, _ROOT / "tools/artpipe"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

# Only an explicit test invocation can load optional image libraries early.
if __name__ == "__main__" and sys.argv[1:2] == ["test"]:
    import testrun
    testrun.start_setup(sys.argv[2:])

import corpus
import gallery
import layer_check
from paths import code_root as ROOT, runtime_home
import regress
import samples

OUT = runtime_home / "output/artpipe"


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main():
    if sys.argv[1:2] == ["bench"]:
        # The block bench owns its options (docs: eval/artpipe/blocks/README.md).
        bench_dir = ROOT / "eval/artpipe/blocks"
        if not (bench_dir / "harness.py").is_file():
            return {"ok": False, "error": "eval/artpipe/blocks is not installed in this checkout"}
        sys.path.insert(0, str(bench_dir))
        import harness
        return harness.command(sys.argv[2:])
    ap = Parser(
        description="Artpipe developer tools (tests, benches, local review gallery, regression and corpus)."
    )
    sub = ap.add_subparsers(dest="command", required=True)
    docs = sub.add_parser("docs", help="lint, coverage and stale checks (docs/dev/process/DOCS.md), or generate a plugin guide")
    docs.add_argument("kind", nargs="?", help="plugin kind whose guide to print or --write")
    docs.add_argument("--lint", action="store_true", help="front matter, size caps, links, privacy")
    docs.add_argument("--coverage", action="store_true", help="modules and commands no doc mentions")
    docs.add_argument("--stale", action="store_true", help="docs whose covered code changed since verified")
    docs.add_argument("--history-report", nargs="?", const="-", metavar="PATH",
                      help="return the history-phrase hit list (warnings) in the JSON, or write it to a new PATH")
    writes = docs.add_mutually_exclusive_group()
    writes.add_argument("--write", action="store_true")
    writes.add_argument("--record-rules", action="store_true", help="append rules from a capability's full description")
    corpus.add_parser(sub)
    tests = sub.add_parser("test", help="check recipes and run offline tests")
    if sys.argv[1:2] == ["test"]:
        import testrun
        testrun.add_options(tests)
    gallery.add_parser(sub)
    layer_check.add_parser(sub)
    quality_cmd = sub.add_parser("quality", help="rebuild workflow evidence or show one record")
    quality_cmd.add_argument("kind", nargs="?")
    quality_cmd.add_argument("--source", choices=["independent"], help="read only the independent example ratings")
    feedback = sub.add_parser("feedback", help="summarize local owner feedback")
    feedback.add_argument("--kind")
    feedback.add_argument("--json", action="store_true", help="include latest item records")
    regress.add_parser(sub)
    samples.add_parser(sub)
    mutate_cmd = sub.add_parser("mutate", allow_abbrev=False,
                                help="run module mutations or plan, run and report on a batch")
    if sys.argv[1:2] == ["mutate"]:
        import mutate
        mutate.add_arguments(mutate_cmd)
    sweep_cmd = sub.add_parser("sweep", help="dev bench: sweep a 2D character task across models x prompt styles x seeds")
    sweep_cmd.add_argument("spec", nargs="?", help="JSON sweep spec path, inline object, or - for stdin")
    sweep_cmd.add_argument("--describe", action="store_true", help="print the spec format, checks and review policy")
    sweep_cmd.add_argument("--out", help="output directory for sweep.json and review cache")
    sweep_cmd.add_argument("--priority", type=int, default=1, help="GPU queue priority (default 1)")
    sweep_cmd.add_argument("--dry-run", action="store_true", help="validate spec and print model-grouped job plan only")
    sweep_cmd.add_argument("--no-record", action="store_true", help="do not update the ./art models --tasks overlay")
    sweep_cmd.add_argument("--replace-recorded", action="store_true", help="let weaker evidence replace an existing --tasks row (kept in history)")
    sweep_cmd.add_argument("--write-checked-in", action="store_true", help="update workflows/artpipe/character2d/tasks.json")
    bench = sub.add_parser("bench", help="run a building block's bench on the shared case sets", add_help=False)
    bench.add_argument("bench_args", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    if args.command == "corpus":
        return corpus.command(args)
    if args.command == "samples":
        return samples.command(args)
    if args.command == "test":
        import main as art_main
        import testrun
        return testrun.command(args, art_main.check)
    if args.command == "docs":
        import docs_tool
        if args.record_rules and (args.lint or args.stale or args.coverage or args.history_report is not None):
            raise ValueError("Use --record-rules separately from documentation reports")
        result = docs_tool.command(args, ROOT)
        if result is not None:
            return result
        import registry
        if args.kind is None:
            raise ValueError("Expected --lint, --coverage, --stale or a plugin kind")
        if args.kind not in registry.PLUGINS:
            raise ValueError("Expected a plugin kind")
        if args.record_rules:
            import doc_rules
            return {"ok": True, "rules": doc_rules.record(ROOT, registry.BASE / args.kind,
                                                          registry.PLUGINS[args.kind]["doc"])}
        if args.write:
            return {"ok": True, "guide": registry.write_guide(args.kind)}
        return {"ok": True, "markdown": registry.markdown(registry.PLUGINS[args.kind])}
    if args.command == "quality":
        import main as art_main
        import quality
        return quality.command(OUT.parents[1], art_main.ROUTE.keys(), args.kind, args.source)
    if args.command == "feedback" or (args.command == "gallery" and args.serve):
        import review_server
        if args.command == "feedback":
            return review_server.summary(OUT.parents[1], args.kind, args.json)
        return review_server.serve(OUT.parents[1], args.port, args.watch, args.host, tags=not args.no_tags, samples_only=args.samples_only)
    if args.command == "layermove":
        return layer_check.command(args)
    if args.command == "gallery":
        return gallery.command(ROOT, OUT.parents[1], args)
    if args.command == "sweep":
        import tune_sweep
        from main import parse_document
        if args.describe:
            return tune_sweep.describe()
        if not args.spec or not args.out:
            raise ValueError("sweep needs SPEC and --out DIR (or --describe)")
        spec_doc = parse_document(sys.stdin.read()) if args.spec == "-" else (
            parse_document(args.spec) if args.spec.lstrip().startswith("{")
            else parse_document(Path(args.spec).expanduser().read_text(encoding="utf-8"))
        )
        return tune_sweep.run_sweep(
            spec_doc, out_dir=Path(args.out).expanduser(), priority=args.priority, dry_run=args.dry_run,
            record_task=not args.no_record, write_checked_in=args.write_checked_in,
            replace_recorded=args.replace_recorded, root=ROOT, home=OUT.parents[1],
        )
    if args.command == "regress":
        import main as art_main
        return regress.command(args, art_main.run, art_main.api, art_main.ROUTE)
    if args.command == "mutate":
        import mutate
        return mutate.command(args, ROOT)
    raise ValueError(f"Unknown dev command: {args.command}")


def cli():
    try:
        result = main()
    except Exception as e:
        code = getattr(e, "code", "invalid_request" if isinstance(e, (ValueError, KeyError, TypeError)) else "runtime_error")
        result = {"ok": False, "error": str(e), "code": code, "type": "urn:artpipe:" + code,
                  "title": code.replace("_", " ").capitalize(), "detail": str(e),
                  "retryable": isinstance(e, (TimeoutError, ConnectionError))}
        codes = getattr(e.__cause__ or e, "codes", None)
        if codes:
            result["codes"] = codes
    if sys.argv[1:2] == ["test"] and "--full" in sys.argv[2:]:
        import testrun
        for line in testrun.full_lines(result):
            print(line, flush=True)
        return 0 if result["ok"] else 1
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")), flush=True)
    if "skip_reasons" in result:
        import testrun
        print(testrun.skipped_line(result), file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(cli())
