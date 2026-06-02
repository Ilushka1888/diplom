from pathlib import Path

from syscall_detector.collector.strace_parser import parse_strace_line
from syscall_detector.collector.writer import JsonlWriter


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_log = project_root / "data" / "raw" / "demo_strace.log"
    jsonl_path = project_root / "data" / "raw" / "demo_events.jsonl"

    if not raw_log.exists():
        raise FileNotFoundError(f"Файл не найден: {raw_log}")

    writer = JsonlWriter(jsonl_path)

    with raw_log.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            event = parse_strace_line(line)
            if event is not None:
                writer.write_event(event)

    print(f"Parsed events saved to: {jsonl_path}")


if __name__ == "__main__":
    main()