"""Bootstrap for the ``run_python`` child process. The sandbox passes this source to ``python -I -S -B -c``.

It is never imported by the package. It reads ``{"root", "code"}`` as JSON on stdin, installs the guard, runs the code
in a second thread and leaves through ``os._exit``, so no user finalizer runs after the interpreter drops its audit hooks.

The barrier is a default-deny audit hook, which Python code cannot remove. Only the standard library is importable:
no site-packages (so no solver), no native module outside ``NATIVE``, no sockets, no child processes. File access is
limited to the workspace directory. This is an in-process guard, not an OS boundary: it does not claim to stop
memory-corruption exploits against CPython itself, and code that digs out the unwrapped ``os.stat`` can still learn
whether an outside file exists (its content stays unreadable, because every open is audited).
"""

import sys


def _install(root):
    import _imp
    import _io
    import _stat
    import _thread  # noqa: F401  (kept loaded: threading needs it)
    import os

    on_windows = os.name == "nt"
    native_os = sys.modules["nt" if on_windows else "posix"]
    lib_dir = os.path.dirname(os.path.abspath(os.__file__))
    dll_dirs = [os.path.join(sys.base_prefix, "DLLs")] if on_windows else [os.path.join(lib_dir, "lib-dynload")]
    sys.path[:] = [lib_dir, *dll_dirs]
    sys.dont_write_bytecode = True

    # Loaded while cached bytecode is still readable, so the usual imports stay fast.
    import base64, bisect, collections, copy, csv, dataclasses, datetime, decimal, enum, fractions, functools  # noqa: E401,F401
    import genericpath, hashlib, heapq, io, itertools, json, math, operator, pathlib, random, re, statistics  # noqa: E401,F401
    import string, textwrap, threading, time, traceback, typing  # noqa: E401,F401

    deny_import = frozenset(
        # solvers and the benchmark's own code
        "ortools resched_bench verl_env scipy pulp cvxpy cvxopt pyomo gurobipy cplex docplex highspy mip pyscipopt xpress mosek "
        "minizinc pyjobshop job_shop_lib hexaly localsolver z3 pysat casadi ecos osqp scs clarabel "
        # network
        "socket _socket ssl _ssl http ftplib smtplib poplib imaplib nntplib telnetlib xmlrpc socketserver webbrowser "
        "wsgiref asyncio _asyncio _overlapped select selectors requests httpx urllib3 aiohttp "
        # processes, native code and C-level file access
        "subprocess _posixsubprocess multiprocessing _multiprocessing pty ctypes _ctypes cffi _winapi winreg msvcrt mmap "
        "marshal gc sqlite3 _sqlite3 dbm _dbm _gdbm tkinter _tkinter _msi _wmi readline _xxsubinterpreters "
        "signal _signal _xxinterpchannels _interpreters _testcapi _testinternalcapi importlib_metadata pip setuptools site".split()
    )
    deny_submodule = frozenset(("urllib.request", "urllib.error", "urllib.response", "urllib.robotparser"))
    NATIVE = frozenset(
        "_abc _ast _bisect _blake2 _bz2 _codecs _codecs_cn _codecs_hk _codecs_iso2022 _codecs_jp _codecs_kr _codecs_tw "
        "_collections _contextvars _csv _datetime _decimal _elementtree _functools _hashlib _heapq _io _json _locale "
        "_lzma _md5 _multibytecodec _opcode _operator _pickle _queue _random _sha1 _sha2 _sha256 "
        "_sha3 _sha512 _sre _stat _statistics _string _struct _symtable _thread _tokenize _tracemalloc _typing "
        "_uuid _warnings _weakref _zoneinfo array atexit audioop binascii cmath errno itertools math pyexpat "
        "time unicodedata zlib".split()
    )
    allowed_events = frozenset(
        "compile exec builtins.id builtins.input builtins.breakpoint object.__getattr__ object.__setattr__ "
        "object.__delattr__ sys._getframe sys._getframemodulename sys.excepthook sys.unraisablehook array.__new__ "
        "glob.glob glob.glob/2 os.walk os.fwalk os.putenv os.unsetenv pathlib.Path.glob pathlib.Path.rglob pathlib.Path.walk "
        "pickle.find_class marshal.dumps tempfile.mkstemp tempfile.mkdtemp time.sleep _thread.start_new_thread "
        "_thread.start_joinable_thread shutil.copyfile shutil.copymode shutil.copystat shutil.copytree shutil.move "
        "shutil.rmtree shutil.make_archive shutil.unpack_archive".split()
    )
    one_path = frozenset("os.listdir os.scandir os.mkdir os.rmdir os.remove os.chmod os.utime os.truncate".split())
    two_paths = frozenset(("os.rename", "_winapi.CopyFile2"))

    sep = os.sep
    norm = str.lower if on_windows else str
    root_prefix = norm(root).rstrip(sep) + sep
    lib_prefixes = tuple(norm(d) + sep for d in (lib_dir, *dll_dirs))
    read_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_CLOEXEC", 0)
    write_flags = os.O_RDWR | os.O_CREAT

    def make_hook():
        # User code can reach this frame through the traceback of a refused call. So the hook has no globals, no closure
        # and no Python helpers: everything it uses is an immutable value or a C function bound as a default argument.
        def hook(
            event, args, *, allowed_events=allowed_events, one_path=one_path, two_paths=two_paths, deny_import=deny_import,
            deny_submodule=deny_submodule, NATIVE=NATIVE, root=root, root_prefix=root_prefix, lib_prefixes=lib_prefixes,
            other_flags=~read_flags, sep=sep, norm=norm, null_device=("\\\\.\\nul", "/dev/null"),
            importlib_file="<frozen importlib._bootstrap_external>", guard_file=_install.__code__.co_filename,
            full=native_os._getfullpathname if on_windows else None, lstat=native_os.lstat, getcwd=native_os.getcwd,
            frame=sys._getframe, s_islnk=_stat.S_ISLNK, reparse=(0xA000000C, 0xA0000003), type=type, str=str, int=int,
            len=len, getattr=getattr, OSError=OSError, ImportError=ImportError, PermissionError=PermissionError,
        ):  # fmt: skip
            if event in allowed_events:
                return
            if event == "import":
                name = "".join((args[0],))
                if name.partition(".")[0] in deny_import or name in deny_submodule:
                    raise ImportError("run_python sandbox: import of '" + name + "' is blocked")
                if args[1] is not None:  # a native extension about to be loaded
                    file = norm("".join((args[1],)))
                    stem = file.replace("/", sep).rpartition(sep)[2].partition(".")[0]
                    if (
                        name.rpartition(".")[2] not in NATIVE or stem not in NATIVE
                        or not file.startswith(lib_prefixes) or "-packages" in file or ".." in file
                    ):  # fmt: skip
                        raise ImportError("run_python sandbox: native module '" + name + "' is blocked")
                return
            if event == "open":
                paths = (args[0],)
                read_only = type(args[2]) is int and not args[2] & other_flags
            elif event in one_path:
                paths = (args[0],)
                read_only = event == "os.listdir" or event == "os.scandir"
            elif event in two_paths:
                paths = (args[0], args[1])
                read_only = False
            else:
                raise PermissionError("run_python sandbox: '" + event + "' is blocked")

            for path in paths:
                if type(path) is int:
                    continue  # a descriptor: it can only come from an open() that was already checked
                if path is None:
                    path = "."
                if type(path) is not str:
                    raise PermissionError("run_python sandbox: path must be a str")
                if full is not None:
                    ap = full(path)
                else:
                    parts = []
                    for c in (path if path[:1] == "/" else getcwd() + "/" + path).split("/"):
                        if c == "..":
                            parts = parts[:-1]
                        elif c and c != ".":
                            parts = [*parts, c]
                    ap = "/" + "/".join(parts)
                low = norm(ap)
                if "private_eval" in low or "private_eval" in norm(path):
                    raise PermissionError("run_python sandbox: access to private_eval is blocked")
                if low + sep == root_prefix or low == root_prefix or low in null_device:
                    continue
                if low.startswith(root_prefix):
                    rel = ap[len(root_prefix):]
                    if full is not None and ":" in rel:
                        raise PermissionError("run_python sandbox: alternate data streams are blocked")
                    cur = root
                    for part in rel.split(sep):
                        cur = cur + sep + part
                        try:
                            st = lstat(cur)
                        except OSError:
                            break  # nothing below this point exists yet
                        if s_islnk(st.st_mode) or getattr(st, "st_reparse_tag", 0) in reparse:
                            raise PermissionError("run_python sandbox: links inside the workspace are not followed")
                    continue
                if read_only and (low + sep).startswith(lib_prefixes) and "-packages" not in low:
                    f = frame(0)
                    while f is not None and f.f_code.co_filename == guard_file:
                        f = f.f_back
                    if f is not None and f.f_code.co_filename == importlib_file:
                        continue  # the import system reading the standard library
                raise PermissionError("run_python sandbox: path is outside the workspace")

        return hook

    # Two separate function objects, both built before anything in ``os`` is wrapped below. Only the second is reachable
    # by user code (through the wrappers), and tampering with it does not affect the audit hook.
    audit_hook, wrapper_check = make_hook(), make_hook()

    def check(path, write):
        wrapper_check("open", (path, None, write_flags if write else 0))

    # Accept PathLike objects by converting them once, up front: the hook itself refuses anything but str.
    fspath, quiet_false = os.fspath, ("exists", "isfile", "isdir", "islink", "lexists")

    def plain(path):
        if path is None or type(path) is int:
            return path
        path = fspath(path)
        return "".join((path,)) if isinstance(path, str) else path

    def wrap(fn, n_paths, write):
        def call(*args, **kwargs):
            if any(kwargs.get(k) is not None for k in ("dir_fd", "src_dir_fd", "dst_dir_fd")):
                raise PermissionError("run_python sandbox: dir_fd is blocked")
            args = list(args)
            for i in range(min(n_paths, len(args))):
                args[i] = plain(args[i])
                check(args[i], write)
            for k in ("path", "src", "dst"):
                if k in kwargs:
                    kwargs[k] = plain(kwargs[k])
                    check(kwargs[k], write)
            return fn(*args, **kwargs)

        call.__name__ = call.__qualname__ = fn.__name__
        return call

    one_read = "stat lstat access readlink listdir scandir statvfs pathconf"
    one_write = "mkdir rmdir remove unlink chmod lchmod chown lchown utime truncate mkfifo mknod"
    for names, n, write in ((one_read, 1, False), (one_write, 1, True), ("rename replace", 2, True), ("open", 1, False)):
        for name in names.split():
            fn = getattr(native_os, name, None)
            if fn is not None:
                w = wrap(fn, n, write)
                setattr(native_os, name, w)
                setattr(os, name, w)
    for name in quiet_false:  # these must answer False outside the workspace, through the wrapped os.stat / os.lstat
        fn = getattr(genericpath, name, None)
        if fn is not None:
            setattr(os.path, name, fn)
        elif name in ("lexists", "islink"):

            def probe(path, _link=(name == "islink")):
                try:
                    st = os.lstat(path)
                except (OSError, ValueError, AttributeError):
                    return False
                return _stat.S_ISLNK(st.st_mode) if _link else True

            setattr(os.path, name, probe)

    import fnmatch, glob, shutil, tempfile  # noqa: E401,F401  (after wrapping, so they bind the wrapped functions)

    create_builtin, namespace = _imp.create_builtin, type(sys.implementation)

    def guarded_create_builtin(spec):
        name = "".join((spec.name,))
        if name not in NATIVE:
            raise ImportError("run_python sandbox: builtin module '" + name + "' is blocked")
        return create_builtin(namespace(name=name))  # a plain C object: ``name`` cannot change between check and use

    _imp.create_builtin = guarded_create_builtin

    for name in list(sys.modules):  # already imported by the interpreter or by the preload above
        if name.partition(".")[0] in deny_import or name in deny_submodule:
            del sys.modules[name]
    sys.path.append(root)  # helper modules the agent wrote itself
    sys.pycache_prefix = os.path.join(root, ".no_pycache")  # never exists, so sources are always compiled afresh
    sys.addaudithook(audit_hook)


def _run(code, leave):
    import builtins
    import traceback
    import types

    def _quit(code=None):
        raise SystemExit(code)

    status = 1
    try:
        builtins.exit = builtins.quit = _quit  # normally added by ``site``
        main = types.ModuleType("__main__")
        main.__builtins__ = builtins
        sys.modules["__main__"] = main
        sys.argv[:] = ["run_python"]
        try:
            exec(compile(code, "<run_python>", "exec"), main.__dict__)
            status = 0
        except SystemExit as exc:
            if exc.code is None:
                status = 0
            elif type(exc.code) is int:
                status = exc.code & 0xFF
            else:
                print(exc.code, file=sys.stderr)
        except BaseException as exc:
            traceback.print_exception(type(exc), exc, exc.__traceback__.tb_next)
        for thread in sys.modules["threading"].enumerate():
            if not thread.daemon and thread.ident not in (MAIN_THREAD, sys.modules["_thread"].get_ident()):
                thread.join()
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            leave(status)


def _main():
    import _signal
    import _thread
    import json
    import os

    global MAIN_THREAD
    MAIN_THREAD = _thread.get_ident()
    payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    _signal.signal(_signal.SIGINT, _signal.SIG_IGN)
    leave = os._exit
    _install(payload["root"])
    # The main thread only waits: user code never runs on it, so user code cannot make it return and finalize normally.
    never = _thread.allocate_lock()
    never.acquire()
    _thread.stack_size(16 * 1024 * 1024)
    _thread.start_new_thread(_run, (payload["code"], leave))
    while True:
        try:
            never.acquire()
        except BaseException:  # noqa: BLE001
            pass


if __name__ == "__main__":
    _main()
