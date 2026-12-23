"""Data validation, stratified splitting, and two-qubit state-vector encoding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

STATE_SIZE = 4


@dataclass
class DataSplit:
    train_indices: np.ndarray
    test_indices: np.ndarray
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


def validate_samples(samples: pd.DataFrame) -> None:
    required = {"sample_id", "x1", "x2", "label", "noise"}
    missing = required.difference(samples.columns)
    if missing:
        raise ValueError(f"Missing sample columns: {sorted(missing)}")
    if samples["sample_id"].duplicated().any():
        raise ValueError("sample_id values must be unique")
    if samples[["x1", "x2", "label", "noise"]].isna().any().any():
        raise ValueError("Samples cannot contain missing values")
    if not np.isfinite(samples[["x1", "x2"]].to_numpy()).all():
        raise ValueError("Feature values must be finite")
    if not set(samples["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary 0 or 1")


def split_samples(samples: pd.DataFrame, seed: int = 42) -> DataSplit:
    """Split before any model fitting; indices refer to the fixed original sample."""
    validate_samples(samples)
    indices = np.arange(len(samples))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.25,
        random_state=seed,
        stratify=samples["label"].to_numpy(),
    )
    features = samples[["x1", "x2"]].to_numpy(dtype=float)
    labels = samples["label"].to_numpy(dtype=int)
    return DataSplit(
        train_indices=train_indices,
        test_indices=test_indices,
        x_train=features[train_indices],
        x_test=features[test_indices],
        y_train=labels[train_indices],
        y_test=labels[test_indices],
    )


def angles(features: np.ndarray) -> tuple[float, float]:
    first, second = (float(value) for value in features)
    return float(np.pi * np.tanh(first)), float(np.pi * np.tanh(second))


def rotation_y(angle: float) -> np.ndarray:
    return np.array(
        [[np.cos(angle / 2), -np.sin(angle / 2)], [np.sin(angle / 2), np.cos(angle / 2)]],
        dtype=complex,
    )


def encode_sample(features: np.ndarray, depth: int = 1) -> np.ndarray:
    """Encode two features into a normalized four-amplitude two-qubit state."""
    if not 1 <= depth <= 5:
        raise ValueError("Encoding depth must be between 1 and 5")
    if np.asarray(features).shape != (2,) or not np.isfinite(features).all():
        raise ValueError("Each sample must contain exactly two finite features")
    first, second = angles(features)
    state = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=complex,
    )
    for layer in range(depth):
        theta = first + layer * 0.35 * first * second
        phi = second - layer * 0.35 * first * second
        local_rotation = np.kron(rotation_y(theta), rotation_y(phi))
        state = cnot @ local_rotation @ state
        state[3] *= np.exp(0.5j * (layer + 1) * first * second)  # controlled phase
        state /= np.linalg.norm(state)
    return state


def encode_dataset(features: np.ndarray, depth: int = 1) -> np.ndarray:
    matrix = np.asarray(features, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != 2:
        raise ValueError("features must have shape (n_samples, 2)")
    return np.array([encode_sample(row, depth) for row in matrix], dtype=complex)


def state_norms(states: np.ndarray) -> np.ndarray:
    return np.linalg.norm(states, axis=1)
