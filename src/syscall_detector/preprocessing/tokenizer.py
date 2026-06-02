from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def load_syscalls_from_jsonl(path: str | Path) -> list[str]:
    path = Path(path)
    syscalls: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            syscall = obj.get("syscall")
            if isinstance(syscall, str) and syscall:
                syscalls.append(syscall)

    return syscalls


def build_vocab(syscalls: list[str], min_freq: int = 1) -> dict[str, int]:
    counter = Counter(syscalls)

    vocab: dict[str, int] = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1,
    }

    for syscall, freq in counter.items():
        if freq >= min_freq and syscall not in vocab:
            vocab[syscall] = len(vocab)

    return vocab


def encode_syscalls(syscalls: list[str], vocab: dict[str, int]) -> list[int]:
    unk_id = vocab[UNK_TOKEN]
    return [vocab.get(syscall, unk_id) for syscall in syscalls]


def save_vocab(vocab: dict[str, int], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path: str | Path) -> dict[str, int]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)