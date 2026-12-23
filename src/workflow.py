"""Settings, test-sample filters, and reproducible exports."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

DEFAULT_SETTINGS: dict[str, Any] = {
    "seed": 42,
    "n_samples": 240,
    "noise": 0.22,
    "depth": 1,
    "workflow": "1 · Inputs",
    "result_filter": "All test samples",
    "selected_sample": None,
}
RESULT_FILTERS = [
    "All test samples",
    "Quantum errors",
    "Classical errors",
    "Both correct",
    "Both wrong",
    "Class 0",
    "Class 1",
]


def reset_settings() -> dict[str, Any]:
    return DEFAULT_SETTINGS.copy()


def settings_changes(current: dict[str, Any], reference: dict[str, Any] | None = None) -> list[str]:
    base = reset_settings() if reference is None else reference
    labels = {"seed": "random seed", "n_samples": "sample count", "noise": "noise", "depth": "encoding depth"}
    changes = []
    for key, label in labels.items():
        if current.get(key) != base.get(key):
            before = base.get(key)
            after = current.get(key)
            if key == "n_samples":
                before = f"{before} samples"
                after = f"{after} samples"
            elif key == "noise":
                before = f"{before:.2f}"
                after = f"{after:.2f}"
            changes.append(f"{label}: {before} → {after}")
    return changes


def filter_results(results: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    if filter_name == "All test samples":
        return results.copy()
    if filter_name == "Quantum errors":
        return results.loc[results["label"] != results["quantum_prediction"]].copy()
    if filter_name == "Classical errors":
        return results.loc[results["label"] != results["classical_prediction"]].copy()
    if filter_name == "Both correct":
        return results.loc[
            (results["label"] == results["quantum_prediction"])
            & (results["label"] == results["classical_prediction"])
        ].copy()
    if filter_name == "Both wrong":
        return results.loc[
            (results["label"] != results["quantum_prediction"])
            & (results["label"] != results["classical_prediction"])
        ].copy()
    if filter_name in {"Class 0", "Class 1"}:
        return results.loc[results["label"] == int(filter_name[-1])].copy()
    raise ValueError(f"Unknown result filter: {filter_name}")


def results_to_csv(results: pd.DataFrame) -> bytes:
    ordered = [
        "sample_id",
        "original_index",
        "x1",
        "x2",
        "label",
        "quantum_prediction",
        "classical_prediction",
        "nearest_train_fidelity",
        "depth",
        "amplitude_0_real",
        "amplitude_0_imag",
        "amplitude_1_real",
        "amplitude_1_imag",
        "amplitude_2_real",
        "amplitude_2_imag",
        "amplitude_3_real",
        "amplitude_3_imag",
    ]
    missing = set(ordered).difference(results.columns)
    if missing:
        raise ValueError(f"Cannot export; missing columns: {sorted(missing)}")
    return results[ordered].to_csv(index=False, float_format="%.10f").encode("utf-8")


def settings_to_json(settings: dict[str, Any]) -> bytes:
    payload = {
        "project": "Quantum Machine Learning",
        "data_kind": "fictional noisy two-moon samples and CPU NumPy state-vector simulation",
        "settings": settings,
        "simulation_notice": "No quantum hardware, speedup, or quantum-advantage claim",
        "state_map": "four amplitudes, Ry angle encoding, CNOT, controlled phase, normalized each layer",
        "kernel": "absolute squared inner product with first_samples × second_samples shape",
        "tuning": "identical three stratified training folds for both classifiers; untouched test labels",
        "baseline": "StandardScaler plus RBF SVM on identical train/test indices",
        "metrics": "held-out balanced accuracy and measured train/test kernel matrix time",
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
