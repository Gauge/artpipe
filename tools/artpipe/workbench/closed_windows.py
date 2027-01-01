"""Windows process lifetime and commit limits for trusted Workbench scripts."""

from contextlib import ExitStack, contextmanager
import ctypes as c
import os
import subprocess
import time

DWORD, BOOL, HANDLE, SIZE = c.c_uint32, c.c_int32, c.c_void_p, c.c_size_t
JOB_ACCOUNTING = 1
JOB_PROCESS_IDS = 3
JOB_EXTENDED_LIMITS = 9
JOB_MEMORY = 0x200
KILL_ON_CLOSE = 0x2000
HANDLE_LIST = 0x20002
JOB_LIST = 0x2000D
USE_STD_HANDLES = 0x100
CREATE_UNICODE_ENVIRONMENT = 0x400
EXTENDED_STARTUPINFO_PRESENT = 0x80000
CREATE_NO_WINDOW = 0x08000000
WAIT_TIMEOUT = 258
SYNCHRONIZE_QUERY = 0x00101000


class BasicLimits(c.Structure):
    _fields_ = [("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", DWORD),
                ("min_working_set", SIZE), ("max_working_set", SIZE), ("active_limit", DWORD),
                ("affinity", SIZE), ("priority", DWORD), ("scheduling", DWORD)]


class ExtendedLimits(c.Structure):
    _fields_ = [("basic", BasicLimits), ("io_counters", c.c_uint64 * 6), ("process_memory", SIZE),
                ("job_memory", SIZE), ("peak_process_memory", SIZE), ("peak_job_memory", SIZE)]


class Accounting(c.Structure):
    _fields_ = [("times", c.c_int64 * 4), ("page_faults", DWORD), ("total", DWORD),
                ("active", DWORD), ("terminated", DWORD)]


class Startup(c.Structure):
    _fields_ = [("size", DWORD), ("reserved", c.c_wchar_p), ("desktop", c.c_wchar_p), ("title", c.c_wchar_p),
                ("x", DWORD), ("y", DWORD), ("x_size", DWORD), ("y_size", DWORD),
                ("columns", DWORD), ("rows", DWORD), ("fill", DWORD), ("flags", DWORD),
                ("show_window", c.c_uint16), ("reserved_size", c.c_uint16), ("reserved_bytes", c.c_void_p),
                ("stdin", HANDLE), ("stdout", HANDLE), ("stderr", HANDLE)]


class ExtendedStartup(c.Structure):
    _fields_ = [("basic", Startup), ("attributes", c.c_void_p)]


class ProcessInfo(c.Structure):
    _fields_ = [("process", HANDLE), ("thread", HANDLE), ("pid", DWORD), ("tid", DWORD)]


def kernel32():
    kernel = c.WinDLL("kernel32", use_last_error=True)
    ptr, wchar = c.c_void_p, c.c_wchar_p
    signatures = {
        "CreateJobObjectW": (HANDLE, ptr, wchar),
        "SetInformationJobObject": (BOOL, HANDLE, DWORD, ptr, DWORD),
        "QueryInformationJobObject": (BOOL, HANDLE, DWORD, ptr, DWORD, ptr),
        "TerminateJobObject": (BOOL, HANDLE, DWORD),
        "GetCurrentProcess": (HANDLE,),
        "DuplicateHandle": (BOOL, HANDLE, HANDLE, HANDLE, c.POINTER(HANDLE), DWORD, BOOL, DWORD),
        "InitializeProcThreadAttributeList": (BOOL, ptr, DWORD, DWORD, c.POINTER(SIZE)),
        "UpdateProcThreadAttribute": (BOOL, ptr, DWORD, SIZE, ptr, SIZE, ptr, ptr),
        "DeleteProcThreadAttributeList": (None, ptr),
        "CreateProcessW": (BOOL, wchar, wchar, ptr, ptr, BOOL, DWORD, ptr, wchar, ptr, c.POINTER(ProcessInfo)),
        "WaitForSingleObject": (DWORD, HANDLE, DWORD),
        "OpenProcess": (HANDLE, DWORD, BOOL, DWORD),
        "IsProcessInJob": (BOOL, HANDLE, HANDLE, c.POINTER(BOOL)),
        "GetExitCodeProcess": (BOOL, HANDLE, c.POINTER(DWORD)),
        "CloseHandle": (BOOL, HANDLE),
    }
    for name, (result, *args) in signatures.items():
        function = getattr(kernel, name)
        function.restype, function.argtypes = result, args
    return kernel


def check(result, operation):
    if not result:
        error = c.WinError(c.get_last_error())
        raise OSError(f"{operation}: {error}")
    return result


def duplicate(kernel, stack, handle):
    current, target = kernel.GetCurrentProcess(), HANDLE()
    check(kernel.DuplicateHandle(current, handle, current, c.byref(target), 0, True, 2), "duplicate standard handle")
    stack.callback(kernel.CloseHandle, target.value)
    return target.value


@contextmanager
def startup_attributes(kernel, handles, job):
    bytes_needed = SIZE()
    kernel.InitializeProcThreadAttributeList(None, 2, 0, c.byref(bytes_needed))
    storage = c.create_string_buffer(bytes_needed.value)
    check(kernel.InitializeProcThreadAttributeList(storage, 2, 0, c.byref(bytes_needed)), "initialize process attributes")
    try:
        allowed = (HANDLE * len(handles))(*handles)
        jobs = (HANDLE * 1)(job)
        for attribute, values in ((HANDLE_LIST, allowed), (JOB_LIST, jobs)):
            check(kernel.UpdateProcThreadAttribute(storage, 0, attribute, values, c.sizeof(values), None, None),
                  "set process startup attribute")
        yield storage
    finally:
        kernel.DeleteProcThreadAttributeList(storage)


def spawn(kernel, job, words, folder, env, output, fd_handle):
    with ExitStack() as stack:
        null = stack.enter_context(open(os.devnull, "rb"))
        stdin, stdout = (duplicate(kernel, stack, fd_handle(f.fileno())) for f in (null, output))
        attrs = stack.enter_context(startup_attributes(kernel, (stdin, stdout), job))
        startup = ExtendedStartup()
        startup.basic.size = c.sizeof(startup)
        startup.basic.flags = USE_STD_HANDLES
        startup.basic.stdin, startup.basic.stdout, startup.basic.stderr = stdin, stdout, stdout
        startup.attributes = c.cast(attrs, c.c_void_p)
        command = c.create_unicode_buffer(subprocess.list2cmdline(words))
        environment = c.create_unicode_buffer("\0".join(f"{key}={env[key]}" for key in sorted(env, key=str.upper)) + "\0\0")
        process = ProcessInfo()
        flags = CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW
        # Job assignment occurs before the initial thread runs, even on an already nested CI runner.
        check(kernel.CreateProcessW(words[0], command, None, None, True, flags, environment, str(folder),
                                    c.byref(startup), c.byref(process)), "start process in Windows Job Object")
        kernel.CloseHandle(process.thread)
        return process.process


class Child:
    def __init__(self, kernel, job, process):
        self.kernel, self.job, self.process = kernel, job, process
        self.returncode = None

    def query(self, kind, row):
        check(self.kernel.QueryInformationJobObject(self.job, kind, c.byref(row), c.sizeof(row), None),
              "query Windows Job Object")
        return row

    def peak_mib(self):
        return self.query(JOB_EXTENDED_LIMITS, ExtendedLimits()).peak_job_memory / 2**20

    def poll(self, timeout=0):
        wait = self.kernel.WaitForSingleObject(self.process, timeout)
        if wait == WAIT_TIMEOUT:
            return None
        check(wait == 0, "wait for Windows Workbench process")
        status = DWORD()
        check(self.kernel.GetExitCodeProcess(self.process, c.byref(status)), "read Windows Workbench exit code")
        self.returncode = status.value
        return self.returncode

    def member_handles(self, stack, count):
        while count:
            class ProcessIds(c.Structure):
                _fields_ = [("assigned", DWORD), ("count", DWORD), ("ids", SIZE * count)]

            ids = ProcessIds()
            success = self.kernel.QueryInformationJobObject(self.job, JOB_PROCESS_IDS, c.byref(ids), c.sizeof(ids), None)
            if ids.assigned > count:
                count = ids.assigned
                continue
            check(success, "list Windows Job Object members")
            for pid in ids.ids[:ids.count]:
                handle = self.kernel.OpenProcess(SYNCHRONIZE_QUERY, False, pid)
                if handle:
                    stack.callback(self.kernel.CloseHandle, handle)
                    member = BOOL()
                    if self.kernel.IsProcessInJob(handle, self.job, c.byref(member)) and member.value:
                        yield handle
            return

    def finish(self):
        with ExitStack() as stack:
            active = self.query(JOB_ACCOUNTING, Accounting()).active
            handles = list(self.member_handles(stack, active))
            if active:
                check(self.kernel.TerminateJobObject(self.job, 1), "end Windows Workbench process tree")
            deadline = time.monotonic() + 15

            def remaining():
                return max(0, int((deadline - time.monotonic()) * 1000))

            if self.poll(remaining()) is None:
                raise OSError("timed out waiting for the Windows Workbench process to exit")
            for handle in handles:
                if self.kernel.WaitForSingleObject(handle, remaining()) != 0:
                    raise OSError("could not confirm that a Windows Workbench child process exited")
            while self.query(JOB_ACCOUNTING, Accounting()).active:
                if not remaining():
                    raise OSError("timed out waiting for the Windows Workbench process tree to exit")
                time.sleep(.01)


@contextmanager
def process(words, folder, env, output, memory, *, kernel=None, fd_handle=None):
    if fd_handle is None:
        from msvcrt import get_osfhandle
        fd_handle = get_osfhandle
    kernel = kernel if kernel is not None else kernel32()
    with ExitStack() as stack:
        job = check(kernel.CreateJobObjectW(None, None), "create Windows Job Object")
        stack.callback(kernel.CloseHandle, job)
        limits = ExtendedLimits()
        limits.basic.flags = JOB_MEMORY | KILL_ON_CLOSE
        limits.job_memory = memory * 2**20
        check(kernel.SetInformationJobObject(job, JOB_EXTENDED_LIMITS, c.byref(limits), c.sizeof(limits)),
              "set Windows Job Object memory limit")
        handle = spawn(kernel, job, words, folder, env, output, fd_handle)
        stack.callback(kernel.CloseHandle, handle)
        child = Child(kernel, job, handle)
        try:
            yield child
        finally:
            child.finish()
