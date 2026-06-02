from __future__ import annotations

import json
from pathlib import Path

from syscall_detector.preprocessing.tokenizer import (
    build_vocab,
    encode_syscalls,
    load_syscalls_from_jsonl,
    save_vocab,
)
from syscall_detector.preprocessing.windowing import create_windows


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    input_jsonl = project_root / "data" / "raw" / "demo_events.jsonl"
    vocab_path = project_root / "data" / "processed" / "vocab.json"
    dataset_path = project_root / "data" / "processed" / "dataset.json"

    syscalls = load_syscalls_from_jsonl(input_jsonl)
    print(f"Loaded syscalls: {len(syscalls)}")

    vocab = build_vocab(syscalls)
    save_vocab(vocab, vocab_path)
    print(f"Vocab size: {len(vocab)}")

    encoded = encode_syscalls(syscalls, vocab)
    print(f"Encoded sequence length: {len(encoded)}")

    window_size = 4
    stride = 1
    windows = create_windows(encoded, window_size=window_size, stride=stride)

    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = {
        "window_size": window_size,
        "stride": stride,
        "num_windows": len(windows),
        "label_meaning": {
            "0": "normal",
            "1": "anomaly",
        },
        "samples": [
            {"x": window, "y": 0}
            for window in windows
        ],
    }

    with dataset_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"Saved dataset to: {dataset_path}")
    print(f"Total windows: {len(windows)}")


if __name__ == "__main__":
    main()