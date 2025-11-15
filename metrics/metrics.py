from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ClassifierResult:
    """Structured summary of a classifier's evaluation outcome."""

    name: str

    train_time: float
    predict_time: float
    accuracy: float

    confusion_matrix: np.ndarray
    classification_report: dict[str, float | dict[str, float]]

    labels: list[str]
    processors: str

    y_true: list[str]
    y_pred: list[str]

    best_params: dict[str, Any] | None = None

    @property
    def total_time(self) -> float:
        return self.train_time + self.predict_time
