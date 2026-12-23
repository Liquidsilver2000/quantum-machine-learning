"""Independent fidelity-kernel, model, tuning, and metric checks."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

from src.evaluation import balanced_scores, confusion_table, kernel_diagnostics, scenario_table
from src.model import decision_surface, fidelity_kernel, nearest_training, train_experiment


def test_identity_kernel_has_unit_diagonal_bounds_symmetry_and_psd():
    states = np.eye(4, dtype=complex)
    kernel = fidelity_kernel(states)
    np.testing.assert_allclose(kernel, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(np.diag(kernel), 1, atol=1e-12)
    assert kernel.min() >= 0
    assert kernel.max() <= 1
    np.testing.assert_allclose(kernel, kernel.T, atol=1e-12)
    assert np.linalg.eigvalsh(kernel).min() >= -1e-12


def test_test_by_train_kernel_shape_and_independent_inner_products():
    first = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=complex)
    second = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=complex,
    )
    kernel = fidelity_kernel(first, second)
    assert kernel.shape == (2, 4)
    expected = np.abs(first @ second.conj().T) ** 2
    np.testing.assert_allclose(kernel, expected, atol=1e-12)


def test_default_kernel_shapes_and_numerical_diagnostics(experiment1):
    diagnostics = kernel_diagnostics(experiment1)
    assert diagnostics["train_shape"] == (180, 180)
    assert diagnostics["test_by_train_shape"] == (60, 180)
    assert diagnostics["maximum_diagonal_deviation"] < 1e-12
    assert diagnostics["symmetry_error"] < 1e-12
    assert diagnostics["minimum_value"] >= 0
    assert diagnostics["maximum_value"] <= 1
    assert diagnostics["minimum_eigenvalue"] >= -1e-10
    assert diagnostics["maximum_state_norm_deviation"] < 1e-12


def test_experiment_is_reproducible(samples, experiment1):
    repeated = train_experiment(samples, depth=1, seed=42)
    assert repeated.best_c == experiment1.best_c
    assert repeated.best_classical_c == experiment1.best_classical_c
    assert repeated.best_gamma == experiment1.best_gamma
    np.testing.assert_array_equal(repeated.quantum_predictions, experiment1.quantum_predictions)
    np.testing.assert_array_equal(repeated.classical_predictions, experiment1.classical_predictions)
    np.testing.assert_allclose(repeated.kernel_train, experiment1.kernel_train)
    assert repeated.encoding_ms >= 0
    assert repeated.kernel_ms >= 0


def test_tuning_summaries_use_training_folds_and_independent_parameters(experiment1):
    assert len(experiment1.quantum_cv) == 5
    assert len(experiment1.classical_cv) == 15
    assert experiment1.quantum_cv["balanced_accuracy"].between(0, 1).all()
    assert experiment1.classical_cv["balanced_accuracy"].between(0, 1).all()
    quantum_best = experiment1.quantum_cv.sort_values(
        ["balanced_accuracy", "C"], ascending=[False, True]
    ).iloc[0]
    classical_best = experiment1.classical_cv.sort_values(
        ["balanced_accuracy", "C"], ascending=[False, True]
    ).iloc[0]
    assert experiment1.best_c == quantum_best["C"]
    assert experiment1.best_classical_c == classical_best["C"]
    assert experiment1.best_gamma == classical_best["gamma"]


def test_identical_split_is_used_by_depth_scenarios(experiment1, experiment3):
    np.testing.assert_array_equal(experiment1.split.train_indices, experiment3.split.train_indices)
    np.testing.assert_array_equal(experiment1.split.test_indices, experiment3.split.test_indices)
    np.testing.assert_array_equal(experiment1.split.y_test, experiment3.split.y_test)
    assert experiment1.best_classical_c == experiment3.best_classical_c
    assert experiment1.best_gamma == experiment3.best_gamma


def test_balanced_scores_match_independent_calculations(experiment1):
    scores = balanced_scores(experiment1)
    split = experiment1.split
    assert scores["quantum_balanced_accuracy"] == balanced_accuracy_score(
        split.y_test, experiment1.quantum_predictions
    )
    assert scores["classical_balanced_accuracy"] == balanced_accuracy_score(
        split.y_test, experiment1.classical_predictions
    )
    assert scores["quantum_accuracy"] == accuracy_score(split.y_test, experiment1.quantum_predictions)
    assert scores["classical_accuracy"] == accuracy_score(split.y_test, experiment1.classical_predictions)


def test_confusion_matrix_matches_independent_calculation(experiment1):
    actual = confusion_table(experiment1, "quantum")
    expected = confusion_matrix(experiment1.split.y_test, experiment1.quantum_predictions, labels=[0, 1])
    np.testing.assert_array_equal(actual.to_numpy(), expected)


def test_scenario_table_contains_depths_and_identical_baseline(experiment1, experiment3):
    scenarios = scenario_table([experiment1, experiment3], 1)
    assert len(scenarios) == 3
    assert set(scenarios["depth"].dropna()) == {1, 3}
    classical = scenarios.loc[scenarios["method"].str.startswith("Classical")].iloc[0]
    assert classical["C"] == experiment1.best_classical_c
    assert classical["gamma"] == str(experiment1.best_gamma)
    assert classical["balanced_accuracy"] == 0.95


def test_nearest_training_is_sorted_by_fidelity(experiment1):
    neighbors = nearest_training(experiment1, test_position=0, count=3)
    assert len(neighbors) == 3
    assert neighbors["fidelity"].is_monotonic_decreasing
    assert neighbors["fidelity"].between(0, 1).all()
    assert neighbors["fidelity"].max() == experiment1.kernel_test[0].max()


def test_decision_surfaces_have_grid_shape_and_binary_predictions(experiment1):
    for method in ("quantum", "classical"):
        first, second, predictions = decision_surface(experiment1, method, grid_size=30)
        assert first.shape == second.shape == predictions.shape == (30, 30)
        assert set(np.unique(predictions)).issubset({0, 1})


def test_depth_three_measured_weak_case_is_not_hidden(experiment3):
    scores = balanced_scores(experiment3)
    assert scores["quantum_balanced_accuracy"] < scores["classical_balanced_accuracy"]
    assert scores["quantum_balanced_accuracy"] < 0.80
    assert scores["classical_balanced_accuracy"] == 0.95
