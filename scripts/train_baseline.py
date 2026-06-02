from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from syscall_detector.models.feature_extractor import (
    load_dataset,
    load_vocab,
    samples_to_matrix,
    split_normal_and_anomaly,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    dataset_path = project_root / "data" / "processed" / "dataset.json"
    vocab_path = project_root / "data" / "processed" / "vocab.json"
    model_path = project_root / "data" / "models" / "isolation_forest.joblib"
    meta_path = project_root / "data" / "models" / "isolation_forest_meta.json"

    dataset = load_dataset(dataset_path)
    vocab = load_vocab(vocab_path)

    samples = dataset["samples"]
    x, y = samples_to_matrix(samples)
    x_normal, x_anomaly = split_normal_and_anomaly(x, y)

    if len(x_normal) == 0:
        raise ValueError("Нет нормальных данных для обучения.")

    model = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42,
    )
    model.fit(x_normal)

    train_scores = model.decision_function(x_normal)
    threshold = float(np.percentile(train_scores, 5))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    meta = {
        "model_type": "IsolationForest",
        "vocab_size": len(vocab),
        "window_size": int(x.shape[1]) if len(x.shape) > 1 else 0,
        "num_train_samples": int(len(x_normal)),
        "num_anomaly_samples_in_dataset": int(len(x_anomaly)),
        "threshold": threshold,
        "threshold_rule": "5th percentile of decision_function on normal training samples",
    }

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Model saved to: {model_path}")
    print(f"Meta saved to: {meta_path}")
    print(f"Train normal samples: {len(x_normal)}")
    print(f"Anomaly samples in dataset: {len(x_anomaly)}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Train score min/max: {train_scores.min():.6f} / {train_scores.max():.6f}")


if __name__ == "__main__":
    main()