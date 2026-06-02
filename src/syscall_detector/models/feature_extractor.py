from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_dataset(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_vocab(path: str | Path) -> dict[str, int]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def window_to_flat_vector(window: list[int]) -> np.ndarray:
    return np.array(window, dtype=np.float32)


def samples_to_matrix(samples: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    if not samples:
        return (
            np.empty((0, 0), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    x_rows: list[np.ndarray] = []
    y_rows: list[int] = []

    for sample in samples:
        window = sample["x"]
        label = sample["y"]

        x_rows.append(window_to_flat_vector(window))
        y_rows.append(label)

    x = np.vstack(x_rows).astype(np.float32)
    y = np.array(y_rows, dtype=np.int64)
    return x, y


def split_normal_and_anomaly(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_normal = x[y == 0]
    x_anomaly = x[y == 1]
    return x_normal, x_anomaly