"""Fidelity-kernel SVM and classical RBF comparison with training-only tuning."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessing import DataSplit, encode_dataset, split_samples

C_VALUES = [0.5, 1.0, 2.0, 5.0, 10.0]
GAMMA_VALUES: list[float | str] = [0.5, 1.0, "scale"]


@dataclass
class Experiment:
    depth: int
    split: DataSplit
    quantum_model: SVC
    classical_model: object
    train_states: np.ndarray
    test_states: np.ndarray
    kernel_train: np.ndarray
    kernel_test: np.ndarray
    quantum_cv: pd.DataFrame
    classical_cv: pd.DataFrame
    best_c: float
    best_classical_c: float
    best_gamma: float | str
    quantum_predictions: np.ndarray
    classical_predictions: np.ndarray
    encoding_ms: float
    kernel_ms: float


def fidelity_kernel(first: np.ndarray, second: np.ndarray | None = None) -> np.ndarray:
    """Squared inner products with shape first_samples × second_samples."""
    if first.ndim != 2 or first.shape[1] != 4:
        raise ValueError("State matrix must have four amplitudes per sample")
    other = first if second is None else second
    if other.ndim != 2 or other.shape[1] != 4:
        raise ValueError("State matrix must have four amplitudes per sample")
    kernel = np.abs(first @ other.conj().T) ** 2
    return np.clip(kernel.real, 0.0, 1.0)


def tune_classifiers(
    split: DataSplit,
    train_states: np.ndarray,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use identical stratified training folds for both model families; never touch test labels."""
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    quantum_rows = []
    classical_rows = []
    for fold, (fit_indices, validation_indices) in enumerate(
        folds.split(split.x_train, split.y_train), start=1
    ):
        fit_states = train_states[fit_indices]
        validation_states = train_states[validation_indices]
        fit_y = split.y_train[fit_indices]
        validation_y = split.y_train[validation_indices]
        fit_kernel = fidelity_kernel(fit_states)
        validation_kernel = fidelity_kernel(validation_states, fit_states)
        for c_value in C_VALUES:
            quantum = SVC(C=c_value, kernel="precomputed")
            quantum.fit(fit_kernel, fit_y)
            quantum_score = balanced_accuracy_score(validation_y, quantum.predict(validation_kernel))
            quantum_rows.append({"fold": fold, "C": c_value, "balanced_accuracy": quantum_score})
            for gamma in GAMMA_VALUES:
                classical = make_pipeline(
                    StandardScaler(),
                    SVC(C=c_value, kernel="rbf", gamma=gamma),
                )
                classical.fit(split.x_train[fit_indices], fit_y)
                classical_score = balanced_accuracy_score(
                    validation_y,
                    classical.predict(split.x_train[validation_indices]),
                )
                classical_rows.append(
                    {
                        "fold": fold,
                        "C": c_value,
                        "gamma": gamma,
                        "balanced_accuracy": classical_score,
                    }
                )
    quantum_cv = pd.DataFrame(quantum_rows)
    classical_cv = pd.DataFrame(classical_rows)
    return quantum_cv, classical_cv


def best_parameters(
    quantum_cv: pd.DataFrame,
    classical_cv: pd.DataFrame,
) -> tuple[float, float, float | str, pd.DataFrame, pd.DataFrame]:
    quantum_summary = quantum_cv.groupby("C", as_index=False)["balanced_accuracy"].mean()
    quantum_best = quantum_summary.sort_values(["balanced_accuracy", "C"], ascending=[False, True]).iloc[0]
    classical_summary = classical_cv.groupby(["C", "gamma"], as_index=False)["balanced_accuracy"].mean()
    classical_summary["gamma_order"] = classical_summary["gamma"].map(
        lambda value: float("inf") if value == "scale" else float(value)
    )
    classical_best = classical_summary.sort_values(
        ["balanced_accuracy", "C", "gamma_order"],
        ascending=[False, True, True],
    ).iloc[0]
    return (
        float(quantum_best["C"]),
        float(classical_best["C"]),
        classical_best["gamma"],
        quantum_summary,
        classical_summary.drop(columns="gamma_order"),
    )


def train_experiment(samples: pd.DataFrame, depth: int = 1, seed: int = 42) -> Experiment:
    split = split_samples(samples, seed=seed)
    encoding_start = time.perf_counter()
    train_states = encode_dataset(split.x_train, depth)
    test_states = encode_dataset(split.x_test, depth)
    encoding_ms = (time.perf_counter() - encoding_start) * 1_000
    kernel_start = time.perf_counter()
    kernel_train = fidelity_kernel(train_states)
    kernel_test = fidelity_kernel(test_states, train_states)
    kernel_ms = (time.perf_counter() - kernel_start) * 1_000
    quantum_cv, classical_cv = tune_classifiers(split, train_states, seed)
    best_c, best_classical_c, best_gamma, quantum_summary, classical_summary = best_parameters(
        quantum_cv, classical_cv
    )
    quantum_model = SVC(C=best_c, kernel="precomputed")
    quantum_model.fit(kernel_train, split.y_train)
    classical_model = make_pipeline(
        StandardScaler(),
        SVC(C=best_classical_c, kernel="rbf", gamma=best_gamma),
    )
    classical_model.fit(split.x_train, split.y_train)
    return Experiment(
        depth=depth,
        split=split,
        quantum_model=quantum_model,
        classical_model=classical_model,
        train_states=train_states,
        test_states=test_states,
        kernel_train=kernel_train,
        kernel_test=kernel_test,
        quantum_cv=quantum_summary,
        classical_cv=classical_summary,
        best_c=best_c,
        best_classical_c=best_classical_c,
        best_gamma=best_gamma,
        quantum_predictions=quantum_model.predict(kernel_test),
        classical_predictions=classical_model.predict(split.x_test),
        encoding_ms=encoding_ms,
        kernel_ms=kernel_ms,
    )


def decision_surface(
    experiment: Experiment,
    method: str,
    grid_size: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict a fixed display grid; this is visualization, not another evaluation split."""
    if not 30 <= grid_size <= 100:
        raise ValueError("grid_size must be between 30 and 100")
    features = np.vstack([experiment.split.x_train, experiment.split.x_test])
    first_min, second_min = features.min(axis=0) - 0.35
    first_max, second_max = features.max(axis=0) + 0.35
    first, second = np.meshgrid(
        np.linspace(first_min, first_max, grid_size),
        np.linspace(second_min, second_max, grid_size),
    )
    grid = np.column_stack([first.ravel(), second.ravel()])
    if method == "quantum":
        states = encode_dataset(grid, experiment.depth)
        kernel = fidelity_kernel(states, experiment.train_states)
        predictions = experiment.quantum_model.predict(kernel)
    elif method == "classical":
        predictions = experiment.classical_model.predict(grid)
    else:
        raise ValueError(f"Unknown decision-surface method: {method}")
    return first, second, predictions.reshape(first.shape)


def nearest_training(experiment: Experiment, test_position: int, count: int = 3) -> pd.DataFrame:
    if not 0 <= test_position < len(experiment.test_states):
        raise ValueError("test_position is outside the held-out set")
    fidelity = experiment.kernel_test[test_position]
    order = sorted(range(len(fidelity)), key=lambda index: (-fidelity[index], index))[:count]
    return pd.DataFrame(
        {
            "train_position": order,
            "original_index": experiment.split.train_indices[order],
            "fidelity": fidelity[order],
            "label": experiment.split.y_train[order],
        }
    )
