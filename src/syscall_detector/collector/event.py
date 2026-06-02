from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class SyscallEvent:
    timestamp: str | None
    pid: int | None
    syscall: str
    args_raw: str
    return_code: str | None
    duration_us: float | None = None
    raw_line: str = field(default="")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def now_iso(cls) -> str:
        return datetime.utcnow().isoformat(timespec="milliseconds") + "Z"