"""Chart shape and coordinated-selection regression checks."""

from __future__ import annotations

from src.evaluation import confusion_table
from src.model import decision_surface, nearest_training
from src.visualization import (
    confusion_figure,
    cv_figure,
    data_figure,
    decision_figure,
    kernel_figure,
    nearest_figure,
)


def test_data_chart_has_balanced_classes(samples):
    figure = data_figure(samples)
    assert len(figure.data) == 2
    assert [len(trace.x) for trace in figure.data] == [120, 120]


def test_decision_chart_marks_selected_sample(samples, experiment1):
    surface = decision_surface(experiment1, "quantum", grid_size=30)
    selected = int(experiment1.split.test_indices[0])
    figure = decision_figure(experiment1, samples, "quantum", selected, surface)
    assert figure.data[0].z.shape == (30, 30)
    assert figure.data[-1].name == "Selected"
    assert figure.data[-1].x[0] == samples.iloc[selected]["x1"]


def test_kernel_chart_has_test_rows_train_columns_and_selected_outline(experiment1):
    figure = kernel_figure(experiment1, selected_test_position=0)
    assert figure.data[0].z.shape == (12, 16)
    assert len(figure.layout.shapes) == 1
    assert figure.data[0].zmin == 0
    assert figure.data[0].zmax == 1


def test_confusion_chart_outlines_selected_cell(experiment1):
    table = confusion_table(experiment1, "quantum")
    figure = confusion_figure(table, 0, 0)
    assert len(figure.layout.shapes) == 1
    assert figure.data[0].z.sum() == 60


def test_cv_chart_contains_quantum_and_rbf_parameter_curves(experiment1):
    figure = cv_figure(experiment1)
    assert len(figure.data) == 4
    assert figure.data[0].name == "Fidelity · best C"


def test_nearest_chart_has_three_training_neighbors(samples, experiment1):
    neighbors = nearest_training(experiment1, 0, count=3)
    figure = nearest_figure(neighbors, samples)
    assert len(figure.data[0].x) == 3
    assert figure.data[0].y.max() <= 1
