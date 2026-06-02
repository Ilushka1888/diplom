from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path


def run_strace(command: list[str], output_file: str | Path) -> int:
    if platform.system() == "Windows":
        raise RuntimeError(
            "strace не поддерживается в Windows. Запусти этот код в Linux/WSL "
            "или используй готовый demo_strace.log."
        )

    if shutil.which("strace") is None:
        raise RuntimeError(
            "strace не найден в системе. Установи strace и повтори запуск."
        )

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed = subprocess.run(
        ["strace", "-f", "-tt", "-T", "-o", str(output_path), *command],
        check=False,
        text=True,
    )
    return completed.returncode