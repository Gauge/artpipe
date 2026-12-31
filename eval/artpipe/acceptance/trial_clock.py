"""Account for broker admission waits in a headless caller's work budget."""
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3


QUEUED = {"queued", "blocked"}
RUN_COMMAND = re.compile(r"(?:^|&&\s*)\./art\s+(?:run|make|retry)\b")


def queue_entries(runtime, scopes):
    if not scopes:
        return {}
    database = runtime / "data/artpipe/broker.sqlite3"
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=.05)) as db:
            values = ",".join("?" for _ in scopes)
            rows = db.execute(
                "SELECT json_extract(job,'$.step_scope'), id, state FROM jobs "
                f"WHERE json_extract(job,'$.step_scope') IN ({values}) ORDER BY seq",
                tuple(scopes),
            )
            return {scope: {"id": ticket, "state": state} for scope, ticket, state in rows}
    except sqlite3.Error:
        # Unknown admission state spends work time until it can be read.
        return {}


class WorkClock:
    def __init__(self, trace, runtime):
        self.trace = trace
        self.runtime = runtime
        self.tools = {}
        self.offset = 0
        self.seconds = self.queue_seconds = 0.0
        self.paused = False

    def observe_tools(self, stdout):
        tail = stdout[self.offset:]
        end = tail.rfind(b"\n") + 1
        self.offset += end
        for line in tail[:end].splitlines():
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("type") not in ("assistant", "user"):
                continue
            for item in message["message"].get("content", []):
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "tool_use":
                    args = item.get("input", {})
                    self.tools[item["id"]] = (item["name"] == "run_shell_command" and not args.get("is_background")
                                             and bool(RUN_COMMAND.search(args.get("command", ""))))
                elif item.get("type") == "tool_result":
                    self.tools.pop(item["tool_use_id"], None)

    def runs(self):
        try:
            lines = self.trace.read_bytes().splitlines()
        except FileNotFoundError:
            return []
        rows = {}
        for line in lines:
            try:
                started = json.loads(line)
                manifest = Path(started["manifest"])
                state = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError, KeyError):
                continue
            run_id = state["id"]
            current = (state.get("steps") or [{}])[-1]
            rows[run_id] = {"id": run_id, "state": state["state"], "manifest": str(manifest),
                            "scope": run_id + "/" + current["id"] if "id" in current else None,
                            "overlap_cpu": started["overlap_cpu"]}
        active = [row for row in rows.values() if row["state"] in ("running", "waiting")]
        queue = queue_entries(self.runtime, {row["scope"] for row in active if row["scope"]})
        for row in active:
            ticket = queue.get(row["scope"], {})
            if row["state"] == "running" and ticket.get("state") in QUEUED:
                row.update(state="queued", queue=ticket)
        return active

    def __call__(self, seconds, stdout):
        self.observe_tools(stdout)
        paused = False
        if self.tools and all(self.tools.values()):
            active = self.runs()
            paused = (len(active) == len(self.tools)
                      and all(row["state"] == "queued" and not row["overlap_cpu"] for row in active))
        if self.paused or paused:
            fraction = 1 if self.paused and paused else .5
            self.queue_seconds += fraction * (seconds - self.seconds)
        self.seconds, self.paused = seconds, paused
        return max(0, self.seconds - self.queue_seconds)

    def pending(self):
        return [{**row, "next": f"./art status {row['id']}"} for row in self.runs()]
