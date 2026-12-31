"""A test never draws: while tests run, no model server but a stand-in is reached and no job starts in the installation of the user.

`paths` calls `watch` in every process. A test process is known by what was started (`python -m unittest`, pytest, a test file of this
checkout), so a module that somebody runs by hand is held back too. It hands MARK to the commands it starts; the suite runner sets MARK
itself. The value is the home the tests were started with: a command in a home that a test made for itself runs as always. A process keeps
what it was at its start, also while a test clears the environment."""
import os
from pathlib import Path
import sys

MARK = "ARTPIPE_TESTS"
STAND_IN = 32768        # systems give a stand-in that asks for any free port one from here on; real servers lie below
_test = False


def started_by_tests(main, root):
    """Whether this process itself runs tests."""
    name = getattr(getattr(main, "__spec__", None), "name", None) or ""
    file = Path(getattr(main, "__file__", None) or "")
    return name.partition(".")[0] in ("unittest", "pytest") or file.name == "pytest" or (
        file.name.startswith("test_") and file.resolve().is_relative_to(Path(root) / "eval"))


def allowed(address):
    """A local stand-in, or the separate server that ARTPIPE_TEST_COMFY_PORT names. Sockets that are files are workers of this computer."""
    if not isinstance(address, tuple):
        return True
    host, port = address[:2]
    here = host in ("localhost", "::1") or str(host).startswith("127.")
    return here and (port >= STAND_IN or str(port) == os.environ.get("ARTPIPE_TEST_COMFY_PORT"))


def _home():
    """The home the tests were started with, or None in a process of the user."""
    return getattr(sys, "_artpipe_no_servers", None)      # kept there because tests load this module more than once


def _hook(event, args):
    if event == "socket.connect" and not allowed(args[1]):
        raise ConnectionRefusedError(f"Tests reach no real server while {MARK} is set, so {args[1][0]}:{args[1][1]} is refused; outside a test unset {MARK}")
    if event == "subprocess.Popen":      # a command gets the mark also where the test gave it an environment without it
        (os.environ if args[3] is None else args[3]).setdefault(MARK, _home())


def watch(home, root):
    global _test
    _test = started_by_tests(sys.modules.get("__main__"), root)
    if _test:
        os.environ.setdefault(MARK, _home() or str(home))
    if os.environ.get(MARK) and not _home():
        sys._artpipe_no_servers = os.environ[MARK]
        sys.addaudithook(_hook)      # stays for good


def refuse_job(home):
    """For a command that would start work or stop a server: end it where a test started it for the installation itself."""
    if not _test and _home() and Path(_home()).resolve() == Path(home).resolve():
        raise ValueError(f"{MARK} is set, as in a command that a test started, so nothing starts or stops in {home}; "
                         f"outside a test unset {MARK}, in a test stand in for the drawing or give the command a home of its own")
