"""Wall-clock budgets for optional, read-only CLI probes."""

from contextvars import ContextVar
import time


SECONDS = 2.0
_deadline = ContextVar("diagnostic_deadline", default=None)


def remaining(default):
    deadline = _deadline.get()
    if deadline is None:
        return default
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("Diagnostic probe timed out")
    return left if default is None else min(left, default)


class Budget:
    def __init__(self, seconds=SECONDS):
        self.deadline = time.monotonic() + seconds

    def start(self, fn, *args, **kwargs):
        from queue import Empty, SimpleQueue
        from threading import Thread

        result = SimpleQueue()

        def run():
            _deadline.set(self.deadline)
            try:
                remaining(None)
                result.put((fn(*args, **kwargs), None))
            except Exception as exc:
                result.put((None, exc))

        def finish():
            try:
                value, error = result.get(timeout=max(0, self.deadline - time.monotonic()))
            except Empty:
                raise TimeoutError("Diagnostic probe timed out") from None
            if error is not None:
                raise error
            return value

        # Joining a stalled name lookup or a streaming HTTP response can exceed
        # the socket timeout. Probes only read and cannot delay CLI shutdown.
        Thread(target=run, daemon=True).start()
        return finish

    def call(self, fn, *args, **kwargs):
        return self.start(fn, *args, **kwargs)()


def doctor_parser(subcommands):
    parser = subcommands.add_parser("doctor", description="Without a job: which goals are ready, which need files, and what to do next.")
    parser.add_argument("--verify", action="store_true", help="read and hash every selected pinned file again")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--job", help="check only this job or brief")
    scope.add_argument("--run", help="check a run by ID or manifest, including its GPU queue position")
    scope.add_argument("--plan", nargs="+", metavar="KIND", help="check the same defaults as models --plan")
    parser.add_argument("--full", action="store_true", help="every detail; without a job also every model file Artpipe knows")
