"""A foreground, single-host queue for Artpipe's ordinary run and recover paths."""

import contextlib
import json
import os
import secrets
import sqlite3
import time
import traceback
from pathlib import Path
from urllib.parse import quote

from art_store import limit_rows, project_path
import broker_runner
import comfy_triage
import gpu_cards
from render_lock import render_lock
from runs import Run
import steer


MAX_RETRIES = 3
SCHEMA = """
CREATE TABLE IF NOT EXISTS queue_jobs (
    id INTEGER PRIMARY KEY, job TEXT NOT NULL, doc TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued', retries INTEGER NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0, pid INTEGER, manual INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS queue_active ON queue_jobs(job)
    WHERE state IN ('queued','running');
CREATE TABLE IF NOT EXISTS queue_attempts (
    job_id INTEGER REFERENCES queue_jobs(id), n INTEGER, started REAL NOT NULL,
    log TEXT NOT NULL, manifest TEXT, exit_code INTEGER, ok INTEGER,
    duration REAL, error TEXT, PRIMARY KEY(job_id,n)
);
"""


def add(root, db, job, validate, retries=1):
    if not 0 <= retries <= MAX_RETRIES:
        raise ValueError(f"--retries must be in 0..{MAX_RETRIES}")
    path = (root / Path(job).expanduser()).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Expected a saved Artpipe job under the project root")
    job = path.relative_to(root).as_posix()
    # Snapshot the validated job. Editing its source later cannot redirect a queued run.
    doc = json.dumps(validate(json.loads(path.read_text(encoding="utf-8-sig"))), allow_nan=False)
    with db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT id FROM queue_jobs WHERE job=? AND state IN ('queued','running')",
                         (job,)).fetchone()
        if old:
            raise ValueError(f"Job already queued as {old['id']}")
        key = db.execute("INSERT INTO queue_jobs(job,doc,retries) VALUES (?,?,?)",
                         (job, doc, retries)).lastrowid
    return {"ok": True, "id": key, "state": "queued", **gpu_cards.label()}


def cancel(db, key):
    with db:
        changed = db.execute("UPDATE queue_jobs SET state='cancelled' WHERE id=? AND state='queued'",
                             (key,))
        if not changed.rowcount:
            raise ValueError("Cancel only a queued job. Active renders are left alone")
    return {"ok": True, "id": key, "state": "cancelled", **gpu_cards.label()}


def retry(db, key):
    with db:
        changed = db.execute("""UPDATE OR IGNORE queue_jobs SET state='queued',manual=1
                                WHERE id=? AND state='failed' AND attempts<=?""", (key, MAX_RETRIES))
        if not changed.rowcount:
            active = db.execute("""SELECT active.id FROM queue_jobs failed JOIN queue_jobs active USING (job)
                                   WHERE failed.id=? AND failed.state='failed' AND failed.attempts<=?
                                   AND active.state IN ('queued','running')""", (key, MAX_RETRIES)).fetchone()
            if active:
                raise ValueError(f"Job already queued as {active['id']}")
            raise ValueError(f"Retry only a failed job with fewer than {MAX_RETRIES} retries")
    return {"ok": True, "id": key, "state": "queued", **gpu_cards.label()}


def _attempt(row):
    fields = ("n", "manifest", "log", "exit_code", "ok", "duration", "error")
    result = {k: row[k] for k in fields if row[k] is not None}
    if "ok" in result:
        result["ok"] = bool(result["ok"])
    return result


def read_status(path, key=None, limit=10):
    """Read saved jobs without initializing or changing the queue database."""
    limit_rows(limit)
    if path.is_file():
        with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            db.row_factory = sqlite3.Row
            if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='queue_jobs'").fetchone():
                return status(db, key, limit)
    if key is not None:
        raise ValueError("Unknown queue ID")
    return {"ok": True, "jobs": [], "counts": {}}


def status(db, key=None, limit=10):
    rows = db.execute("""SELECT j.id,j.job,j.state,j.pid,j.attempts,j.retries,a.*
                       FROM queue_jobs j LEFT JOIN queue_attempts a
                       ON j.id=a.job_id AND j.attempts=a.n
                       WHERE ? IS NULL OR j.id=?
                       ORDER BY j.state='running' DESC, j.state='queued' DESC,
                                CASE WHEN j.state='queued' THEN j.id END, j.id DESC LIMIT ?""",
                      (key, key, limit_rows(limit)))
    jobs = []
    for row in rows:
        job = {k: row[k] for k in ("id", "job", "state", "attempts", "retries")} | gpu_cards.label()
        if row["pid"]:
            job["pid"] = row["pid"]
            if os.name == "posix":
                try:
                    os.kill(row["pid"], 0)
                except ProcessLookupError:
                    job["stale"] = True
                except PermissionError:
                    pass
        if key is not None:
            history = db.execute("SELECT * FROM queue_attempts WHERE job_id=? ORDER BY n", (key,))
            job["history"] = [_attempt(a) for a in history]
        elif row["attempts"]:
            job["last"] = _attempt(row)
        jobs.append(job)
    if key is not None and not jobs:
        raise ValueError("Unknown queue ID")
    info = {"ok": True, "jobs": jobs}
    if key is None:
        info["counts"] = dict(db.execute("SELECT state,count(*) FROM queue_jobs GROUP BY state"))
    return info


def _claim(db):
    with db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM queue_jobs WHERE state='queued' ORDER BY id LIMIT 1").fetchone()
        if not row:
            return None
        key, n = row["id"], row["attempts"] + 1
        log = f"data/artpipe/queue/{key}-{n}-{secrets.token_hex(4)}.log"
        db.execute("UPDATE queue_jobs SET state='running', attempts=?,pid=? WHERE id=?",
                   (n, os.getpid(), key))
        db.execute("INSERT INTO queue_attempts(job_id,n,started,log) VALUES (?,?,?,?)",
                   (key, n, time.time(), log))
    return {**row, "attempts": n, "log": log}


def _finish(db, job, code, ok, error=None, *, interrupted=False, retryable=True):
    key, n = job["id"], job["attempts"]
    if code == 0 and ok:
        state = "succeeded"
    elif retryable and n <= (MAX_RETRIES if interrupted else job["retries"]):
        state = "queued"
    else:
        state = "failed"
    with db:
        db.execute("""UPDATE queue_attempts SET exit_code=?,ok=?,error=?,
                      duration=round(max(0,?-started),3) WHERE job_id=? AND n=?""",
                   (code, ok, str(error)[:200] if error else None, time.time(), key, n))
        db.execute("UPDATE queue_jobs SET pid=NULL,manual=0,state=? WHERE id=?", (state, key))
    return state


def _resume_stale(root, db, job, home):
    # The process lease has been reacquired. A crash between the final checkpoint
    # and the SQLite commit must never cause a successful job to execute twice.
    try:
        if job["manifest"]:
            run = Run(root, job["manifest"], home=home or root)
            if run.state["state"] == "failed":
                return _finish(db, job, 1, False, run.state.get("error", "Run failed"), retryable=not run.state.get("cancelled"))
            if len(run.done) == len(run.steps):
                for name in run.done:
                    run.verified(name)
                return _finish(db, job, 0, True)
            # Blender and Qwen can outlive the Python process that launched them.
            for row in run.unfinished:
                step = run.step(row["id"])
                if row is not run.current and row["state"] == "failed":
                    continue
                if steer.backend(step) == "blender" or step.get("engine") == "qwen":
                    return _finish(db, job, -1, False,
                                   "Check the interrupted Blender or Qwen process before retry",
                                   retryable=False)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        return _finish(db, job, -1, False, exc, retryable=False)
    return _finish(db, job, -1, False, "Worker interrupted", interrupted=True)


def _recover(root, manifest, api, manual, home):
    """Never retry over a live or ambiguous ComfyUI submission."""
    run = Run(root, manifest, home=home or root)
    print(json.dumps(run.summary()))
    error = project_path(run.root, run.folder / "error.log")
    if error.is_file():
        print(error.read_text()[-2000:])
    history_states = {}
    for row in run.unfinished:
        graphs = row.get("graphs", [])
        # A kill between POST /prompt and checkpoint() may leave only the API file.
        submitted = list((run.folder / row["id"]).glob("pass-*.api.json"))
        if len(submitted) > len(graphs) and not manual:
            raise ValueError("Unconfirmed prompt. Check ComfyUI before explicit retry")
        for graph in graphs:
            prompt = graph.get("prompt_id")
            if not prompt:
                if not manual:
                    raise ValueError("Unconfirmed prompt. Check ComfyUI before explicit retry")
                continue
            history = api("/history/" + quote(prompt, safe="")).get(prompt)
            state = history and history["status"].get("status_str")
            print(json.dumps({"prompt_id": prompt, "status": state}))
            if state not in ("success", "error"):
                raise ValueError(f"Unresolved prompt {prompt}. Check ComfyUI before retry")
            if comfy_triage.interrupted(history) and not manual:
                raise ValueError(f"Prompt {prompt} was cancelled. Retry it yourself if you want it drawn")
            history_states[prompt] = state
            if state == "success" and "seconds" not in graph and not manual:
                raise ValueError(f"Check completed prompt {prompt} before explicit retry")
    return run.remaining(interrupted=True, prompt_state=lambda key: (history_states[key], None))


def _execute(root, db, job, runner, api, home):
    key, n = job["id"], job["attempts"]

    def on_start(manifest):
        # Called synchronously after the first checkpoint, before any step starts.
        with db:
            db.execute("UPDATE queue_attempts SET manifest=? WHERE job_id=? AND n=?",
                       (manifest, key, n))

    retryable = False
    try:
        log = project_path(root, job["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("x", encoding="utf-8", buffering=1) as out, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                previous = db.execute("""SELECT manifest FROM queue_attempts WHERE job_id=?
                    AND manifest IS NOT NULL ORDER BY n DESC LIMIT 1""", (key,)).fetchone()
                doc = (_recover(root, previous["manifest"], api, job["manual"], home)
                       if previous else json.loads(job["doc"]))
                retryable = True
                code, result = runner(doc, on_start=on_start)
                print(json.dumps(result, ensure_ascii=False))
                ok, error = result.get("ok") is True, result.get("error")
                retryable = not result.get("cancelled")         # what someone cancelled is not started again
            except Exception as exc:
                if getattr(exc, "code", None) != "acceptance_failed":
                    traceback.print_exc()
                raise
    except Exception as exc:
        code, ok, error = 1, False, str(exc)
        retryable = retryable and not broker_runner.cancelled(exc)
    return _finish(db, job, code, ok, error, retryable=retryable)


def drain(root, db, runner, api, *, home=None):
    # This distinct OS lease is released on process death, including SIGKILL.
    # main.run still takes the usual render.lock when it needs the shared GPU.
    counts = {"succeeded": 0, "failed": 0, "retries": 0}
    folder = gpu_cards.folder(home or root).relative_to(home or root)
    with render_lock(project_path(root, str(folder / "queue.lock"))):
        stale = db.execute("""SELECT j.*,a.manifest FROM queue_jobs j JOIN queue_attempts a
                            ON j.id=a.job_id AND j.attempts=a.n WHERE j.state='running'""").fetchall()
        for job in stale:
            state = _resume_stale(root, db, job, home)
            if state != "queued":
                counts[state] += 1
        while job := _claim(db):
            if job["attempts"] > 1:
                counts["retries"] += 1
            state = _execute(root, db, job, runner, api, home)
            if state != "queued":
                counts[state] += 1
    return {"ok": not counts["failed"], **counts}
