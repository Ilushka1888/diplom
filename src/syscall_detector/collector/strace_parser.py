from __future__ import annotations

import re

from syscall_detector.collector.event import SyscallEvent


# Примеры строк:
# openat(AT_FDCWD, "/etc/ld.so.cache", O_RDONLY|O_CLOEXEC) = 3
# read(3, "...", 832) = 832
# close(3) = 0
# 12345 openat(AT_FDCWD, "/tmp/a.txt", O_RDONLY) = 3
# write(1, "hello\n", 6) = 6 <0.000021>

_LINE_RE = re.compile(
    r"""
    ^(?: (?P<pid>\d+)\s+ )?
    (?P<syscall>[a-zA-Z_][a-zA-Z0-9_]*)
    \(
        (?P<args>.*)
    \)
    \s+=\s+
    (?P<ret>.+?)
    (?:\s+<(?P<duration>[0-9.]+)>)?
    $
    """,
    re.VERBOSE,
)


def parse_strace_line(line: str) -> SyscallEvent | None:
    stripped = line.strip()
    if not stripped:
        return None

    match = _LINE_RE.match(stripped)
    if match is None:
        return None

    pid_raw = match.group("pid")
    duration_raw = match.group("duration")

    return SyscallEvent(
        timestamp=None,
        pid=int(pid_raw) if pid_raw else None,
        syscall=match.group("syscall"),
        args_raw=match.group("args"),
        return_code=match.group("ret"),
        duration_us=float(duration_raw) * 1_000_000 if duration_raw else None,
        raw_line=stripped,
    )