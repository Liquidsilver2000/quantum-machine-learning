"""Settings, test-result filters, and export checks."""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)


def _results(experiment):
    split = experiment.split
    frame = pd.DataFrame(
        {
            "sample_id": [f"Q{index + 1:04d}" for index in split.test_indices],
            "original_index": split.test_indices,
            "x1": split.x_test[:, 0],
            "x2": split.x_test[:, 1],
            "label": split.y_test,
            "quantum_prediction": experiment.quantum_predictions,
            "classical_prediction": experiment.classical_predictions,
            "nearest_train_fidelity": experiment.kernel_test.max(axis=1),
            "depth": experiment.depth,
        }
    )
    for index in range(4):
        frame[f"amplitude_{index}_real"] = experiment.test_states[:, index].real
        frame[f"amplitude_{index}_imag"] = experiment.test_states[:, index].imag
    return frame


def test_reset_returns_independent_default_copy():
    changed = reset_settings()
    changed["depth"] = 3
    assert reset_settings() == DEFAULT_SETTINGS
    assert DEFAULT_SETTINGS["depth"] == 1
    assert DEFAULT_SETTINGS["noise"] == 0.22


def test_settings_changes_include_data_and_depth():
    current = {"seed": 7, "n_samples": 360, "noise": 0.35, "depth": 3}
    assert settings_changes(current) == [
        "random seed: 42 → 7",
        "sample count: 240 samples → 360 samples",
        "noise: 0.22 → 0.35",
        "encoding depth: 1 → 3",
    ]


def test_unchanged_settings_have_no_change_message():
    assert settings_changes(reset_settings()) == []


def test_all_and_error_filters(experiment1):
    frame = _results(experiment1)
    assert len(filter_results(frame, "All test samples")) == 60
    quantum = filter_results(frame, "Quantum errors")
    classical = filter_results(frame, "Classical errors")
    assert len(quantum) == 7
    assert len(classical) == 3
    assert (quantum["label"] != quantum["quantum_prediction"]).all()
    assert (classical["label"] != classical["classical_prediction"]).all()


def test_joint_correct_wrong_and_class_filters(experiment1):
    frame = _results(experiment1)
    correct = filter_results(frame, "Both correct")
    wrong = filter_results(frame, "Both wrong")
    assert (
        (correct["label"] == correct["quantum_prediction"])
        & (correct["label"] == correct["classical_prediction"])
    ).all()
    assert (
        (wrong["label"] != wrong["quantum_prediction"]) & (wrong["label"] != wrong["classical_prediction"])
    ).all()
    assert len(filter_results(frame, "Class 0")) == 30
    assert len(filter_results(frame, "Class 1")) == 30


def test_unknown_filter_is_rejected(experiment1):
    with pytest.raises(ValueError, match="Unknown result filter"):
        filter_results(_results(experiment1), "Not a filter")


def test_csv_round_trip_preserves_predictions_and_amplitudes(experiment1):
    frame = _results(experiment1)
    exported = pd.read_csv(io.BytesIO(results_to_csv(frame)))
    assert len(exported) == 60
    assert exported["sample_id"].tolist() == frame["sample_id"].tolist()
    assert exported["quantum_prediction"].tolist() == frame["quantum_prediction"].tolist()
    assert exported["amplitude_3_imag"].notna().all()
    assert "nearest_train_fidelity" in exported


def test_empty_csv_keeps_header(experiment1):
    frame = _results(experiment1).iloc[0:0]
    exported = pd.read_csv(io.BytesIO(results_to_csv(frame)))
    assert exported.empty
    assert "sample_id" in exported


def test_csv_missing_required_column_is_rejected(experiment1):
    frame = _results(experiment1)
    with pytest.raises(ValueError, match="missing columns"):
        results_to_csv(frame.drop(columns="depth"))


def test_json_round_trip_contains_simulation_and_tuning_rules():
    settings = {"seed": 42, "n_samples": 240, "noise": 0.22, "depth": 1}
    payload = json.loads(settings_to_json(settings))
    assert payload["project"] == "Quantum Machine Learning"
    assert payload["settings"] == settings
    assert "No quantum hardware" in payload["simulation_notice"]
    assert "squared inner product" in payload["kernel"]
    assert "untouched test labels" in payload["tuning"]
