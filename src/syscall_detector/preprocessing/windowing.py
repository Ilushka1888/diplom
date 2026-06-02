from __future__ import annotations


def create_windows(
    sequence: list[int],
    window_size: int,
    stride: int = 1,
) -> list[list[int]]:
    if window_size <= 0:
        raise ValueError("window_size must be > 0")

    if stride <= 0:
        raise ValueError("stride must be > 0")

    if len(sequence) < window_size:
        return []

    windows: list[list[int]] = []

    for start in range(0, len(sequence) - window_size + 1, stride):
        window = sequence[start:start + window_size]
        windows.append(window)

    return windows