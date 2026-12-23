"""Held-out scores, kernel diagnostics, and scenario comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.model import Experiment


def balanced_scores(experiment: Experiment) -> dict[str, float]:
    split = experiment.split
    return {
        "quantum_balanced_accuracy": float(
            balanced_accuracy_score(split.y_test, experiment.quantum_predictions)
        ),
        "classical_balanced_accuracy": float(
            balanced_accuracy_score(split.y_test, experiment.classical_predictions)
        ),
        "quantum_accuracy": float(accuracy_score(split.y_test, experiment.quantum_predictions)),
        "classical_accuracy": float(accuracy_score(split.y_test, experiment.classical_predictions)),
        "quantum_cv_best": float(experiment.quantum_cv["balanced_accuracy"].max()),
        "classical_cv_best": float(experiment.classical_cv["balanced_accuracy"].max()),
        "kernel_ms": experiment.kernel_ms,
        "encoding_ms": experiment.encoding_ms,
    }


def scenario_table(experiments: list[Experiment], current_depth: int) -> pd.DataFrame:
    rows = []
    seen = set()
    for experiment in experiments:
        if experiment.depth in seen:
            continue
        seen.add(experiment.depth)
        scores = balanced_scores(experiment)
        rows.append(
            {
                "method": f"Fidelity-kernel SVM · depth {experiment.depth}",
                "depth": experiment.depth,
                "balanced_accuracy": scores["quantum_balanced_accuracy"],
                "accuracy": scores["quantum_accuracy"],
                "cv_balanced_accuracy": scores["quantum_cv_best"],
                "kernel_ms": experiment.kernel_ms,
                "C": experiment.best_c,
                "gamma": "precomputed fidelity",
            }
        )
    classical = experiments[0]
    scores = balanced_scores(classical)
    rows.append(
        {
            "method": "Classical RBF SVM · identical split",
            "depth": np.nan,
            "balanced_accuracy": scores["classical_balanced_accuracy"],
            "accuracy": scores["classical_accuracy"],
            "cv_balanced_accuracy": scores["classical_cv_best"],
            "kernel_ms": np.nan,
            "C": classical.best_classical_c,
            "gamma": str(classical.best_gamma),
        }
    )
    return pd.DataFrame(rows).sort_values("method").reset_index(drop=True)


def confusion_table(experiment: Experiment, method: str) -> pd.DataFrame:
    predictions = {
        "quantum": experiment.quantum_predictions,
        "classical": experiment.classical_predictions,
    }.get(method)
    if predictions is None:
        raise ValueError(f"Unknown confusion-matrix method: {method}")
    matrix = confusion_matrix(experiment.split.y_test, predictions, labels=[0, 1])
    return pd.DataFrame(matrix, index=[0, 1], columns=[0, 1])


def per_class_metrics(experiment: Experiment, method: str) -> pd.DataFrame:
    predictions = {
        "quantum": experiment.quantum_predictions,
        "classical": experiment.classical_predictions,
    }.get(method)
    if predictions is None:
        raise ValueError(f"Unknown per-class method: {method}")
    precision, recall, f1, support = precision_recall_fscore_support(
        experiment.split.y_test,
        predictions,
        labels=[0, 1],
        zero_division=0,
    )
    return pd.DataFrame(
        {"class": [0, 1], "precision": precision, "recall": recall, "f1": f1, "support": support}
    )


def kernel_diagnostics(experiment: Experiment) -> dict[str, float | int | tuple[int, int]]:
    kernel = experiment.kernel_train
    eigenvalues = np.linalg.eigvalsh(kernel)
    return {
        "train_shape": kernel.shape,
        "test_by_train_shape": experiment.kernel_test.shape,
        "maximum_diagonal_deviation": float(np.max(np.abs(np.diag(kernel) - 1))),
        "symmetry_error": float(np.max(np.abs(kernel - kernel.T))),
        "minimum_value": float(kernel.min()),
        "maximum_value": float(kernel.max()),
        "minimum_eigenvalue": float(eigenvalues.min()),
        "maximum_state_norm_deviation": float(
            max(
                np.max(np.abs(np.linalg.norm(experiment.train_states, axis=1) - 1)),
                np.max(np.abs(np.linalg.norm(experiment.test_states, axis=1) - 1)),
            )
        ),
    }
