from __future__ import annotations

import json
from pathlib import Path

import joblib

from syscall_detector.models.feature_extractor import (
    load_dataset,
    load_vocab,
    samples_to_matrix,
    window_to_flat_vector,
)


def classify_window(model, window: list[int], threshold: float) -> dict:
    x = window_to_flat_vector(window).reshape(1, -1)
    score = float(model.decision_function(x)[0])

    predicted_label = 1 if score < threshold else 0
    predicted_name = "anomaly" if predicted_label == 1 else "normal"

    return {
        "window": window,
        "score": score,
        "predicted_label": predicted_label,
        "predicted_name": predicted_name,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    dataset_path = project_root / "data" / "processed" / "dataset.json"
    vocab_path = project_root / "data" / "processed" / "vocab.json"
    model_path = project_root / "data" / "models" / "isolation_forest.joblib"
    meta_path = project_root / "data" / "models" / "isolation_forest_meta.json"

    model = joblib.load(model_path)
    _ = load_vocab(vocab_path)
    dataset = load_dataset(dataset_path)

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    threshold = float(meta["threshold"])

    samples = dataset["samples"]
    x, y = samples_to_matrix(samples)

    print("=== Existing dataset windows ===")
    for idx, sample in enumerate(samples, start=1):
        result = classify_window(
            model=model,
            window=sample["x"],
            threshold=threshold,
        )
        print(
            f"{idx}. window={result['window']} "
            f"score={result['score']:.6f} "
            f"pred={result['predicted_name']} "
            f"true={sample['y']}"
        )

    print("\n=== Custom test windows ===")
    custom_windows = [
        [2, 3, 4, 5],
        [3, 4, 5, 2],
        [2, 2, 2, 2],
        [1, 1, 1, 1],
        [5, 5, 5, 5],
        [2, 5, 2, 5],
    ]

    for idx, window in enumerate(custom_windows, start=1):
        result = classify_window(
            model=model,
            window=window,
            threshold=threshold,
        )
        print(
            f"{idx}. window={result['window']} "
            f"score={result['score']:.6f} "
            f"pred={result['predicted_name']}"
        )

    print("\nThreshold:", threshold)
    print("Matrix shape:", x.shape)


if __name__ == "__main__":
    main()