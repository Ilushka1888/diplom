from syscall_detector.collector.strace_parser import parse_strace_line


def test_parse_simple_openat() -> None:
    line = 'openat(AT_FDCWD, "/etc/ld.so.cache", O_RDONLY|O_CLOEXEC) = 3'
    event = parse_strace_line(line)

    assert event is not None
    assert event.syscall == "openat"
    assert event.pid is None
    assert event.return_code == "3"


def test_parse_with_pid_and_duration() -> None:
    line = '12345 write(1, "hello\\n", 6) = 6 <0.000021>'
    event = parse_strace_line(line)

    assert event is not None
    assert event.pid == 12345
    assert event.syscall == "write"
    assert event.duration_us is not None
    assert event.duration_us > 0


def test_parse_invalid_line() -> None:
    assert parse_strace_line("+++ exited with 0 +++") is None