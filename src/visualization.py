"""Accessible two-moon, decision-boundary, kernel, and validation charts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.model import Experiment

CYAN = "#42DCE8"
ORANGE = "#FFAD66"
PURPLE = "#B7A6FF"
GREEN = "#7EDB9A"
MUTED = "#9DB0C3"
TEXT = "#F4F8FB"
GRID = "rgba(112, 157, 171, 0.16)"


def style_figure(figure: go.Figure, height: int = 410) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 58, "r": 24, "t": 52, "b": 54},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "color": TEXT, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#101827", "font": {"color": TEXT}},
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return figure


def data_figure(samples: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for label, color, symbol in ((0, CYAN, "circle"), (1, ORANGE, "diamond")):
        group = samples.loc[samples["label"] == label]
        figure.add_trace(
            go.Scatter(
                x=group["x1"],
                y=group["x2"],
                mode="markers",
                name=f"Class {label}",
                marker={"size": 8, "color": color, "symbol": symbol, "opacity": 0.66},
                customdata=group[["sample_id"]],
                hovertemplate="%{customdata[0]}<br>x1 %{x:.3f}<br>x2 %{y:.3f}<extra></extra>",
            )
        )
    figure.update_xaxes(title="Continuous feature x1")
    figure.update_yaxes(title="Continuous feature x2")
    return style_figure(figure, height=390)


def decision_figure(
    experiment: Experiment,
    samples: pd.DataFrame,
    method: str,
    selected_original: int,
    surface: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> go.Figure:
    first, second, predictions = surface
    figure = go.Figure(
        go.Contour(
            x=first[0],
            y=second[:, 0],
            z=predictions,
            colorscale=[[0, "rgba(66,220,232,0.20)"], [1, "rgba(183,166,255,0.28)"]],
            contours={"start": -0.5, "end": 1.5, "size": 1, "showlines": True},
            showscale=False,
            hoverinfo="skip",
        )
    )
    split = experiment.split
    test_samples = samples.iloc[split.test_indices].copy()
    predictions_by_method = {
        "quantum": experiment.quantum_predictions,
        "classical": experiment.classical_predictions,
    }
    predicted = predictions_by_method[method]
    for label, color, symbol in ((0, CYAN, "circle"), (1, PURPLE, "diamond")):
        mask = split.y_test == label
        group = test_samples.iloc[np.flatnonzero(mask)]
        figure.add_trace(
            go.Scatter(
                x=group["x1"],
                y=group["x2"],
                mode="markers",
                name=f"Actual class {label}",
                marker={"size": 10, "color": color, "symbol": symbol, "opacity": 0.86},
                customdata=group[["sample_id"]],
                hovertemplate="%{customdata[0]} · actual "
                + str(label)
                + "<br>x1 %{x:.3f}<br>x2 %{y:.3f}<extra></extra>",
            )
        )
    errors = predicted != split.y_test
    if errors.any():
        group = test_samples.iloc[np.flatnonzero(errors)]
        figure.add_trace(
            go.Scatter(
                x=group["x1"],
                y=group["x2"],
                mode="markers",
                name="Misclassified · x",
                marker={"size": 13, "color": ORANGE, "symbol": "x", "line": {"width": 2}},
                customdata=group[["sample_id"]],
                hovertemplate="%{customdata[0]} · error<extra></extra>",
            )
        )
    selected = samples.iloc[[selected_original]]
    figure.add_trace(
        go.Scatter(
            x=selected["x1"],
            y=selected["x2"],
            mode="markers",
            name="Selected",
            marker={"size": 23, "symbol": "diamond-open", "color": ORANGE, "line": {"width": 3}},
            hoverinfo="skip",
        )
    )
    figure.update_xaxes(title="Continuous feature x1")
    figure.update_yaxes(title="Continuous feature x2")
    return style_figure(figure, height=480)


def kernel_figure(experiment: Experiment, selected_test_position: int) -> go.Figure:
    peers = [index for index in range(len(experiment.test_states)) if index != selected_test_position][:11]
    rows = sorted([selected_test_position, *peers])
    columns = list(range(min(16, len(experiment.train_states))))
    kernel = experiment.kernel_test[np.ix_(rows, columns)]
    sample_ids = [f"Q{index + 1:04d}" for index in experiment.split.test_indices[rows]]
    train_ids = [f"Q{index + 1:04d}" for index in experiment.split.train_indices[columns]]
    figure = go.Figure(
        go.Heatmap(
            z=kernel,
            x=train_ids,
            y=sample_ids,
            zmin=0,
            zmax=1,
            colorscale=[[0, "#101827"], [1, CYAN]],
            colorbar={"title": "Fidelity"},
            hovertemplate="%{y} ↔ %{x}<br>Fidelity %{z:.4f}<extra></extra>",
        )
    )
    selected_row = rows.index(selected_test_position)
    figure.add_shape(
        type="rect",
        x0=-0.49,
        x1=len(columns) - 0.51,
        y0=selected_row - 0.45,
        y1=selected_row + 0.45,
        line={"color": ORANGE, "width": 3},
        fillcolor="rgba(0,0,0,0)",
        layer="above",
    )
    figure.update_xaxes(title="First 16 training states")
    figure.update_yaxes(title="Selected test + 11 peers", autorange="reversed")
    return style_figure(figure, height=470)


def confusion_figure(table: pd.DataFrame, actual: int, predicted: int) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=table.to_numpy(),
            x=[f"Pred {label}" for label in table.columns],
            y=[f"Actual {label}" for label in table.index],
            colorscale=[[0, "#101827"], [1, CYAN]],
            text=table.to_numpy(),
            texttemplate="%{text}",
            colorbar={"title": "Samples"},
            hovertemplate="%{y}<br>%{x}<br>Count %{z}<extra></extra>",
        )
    )
    if actual in table.index and predicted in table.columns:
        row = list(table.index).index(actual)
        column = list(table.columns).index(predicted)
        figure.add_shape(
            type="rect",
            x0=column - 0.45,
            x1=column + 0.45,
            y0=row - 0.45,
            y1=row + 0.45,
            line={"color": ORANGE, "width": 3},
            fillcolor="rgba(0,0,0,0)",
            layer="above",
        )
    figure.update_xaxes(title="Predicted class")
    figure.update_yaxes(title="True class")
    return style_figure(figure, height=350)


def cv_figure(experiment: Experiment) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=experiment.quantum_cv["C"].astype(str),
            y=experiment.quantum_cv["balanced_accuracy"],
            mode="lines+markers",
            name="Fidelity · best C",
            line={"color": CYAN, "width": 2.5},
            marker={"size": 9, "symbol": "diamond"},
        )
    )
    for gamma, color, symbol in ((0.5, ORANGE, "circle"), (1.0, PURPLE, "square"), ("scale", GREEN, "x")):
        group = experiment.classical_cv.loc[experiment.classical_cv["gamma"] == gamma]
        figure.add_trace(
            go.Scatter(
                x=group["C"].astype(str),
                y=group["balanced_accuracy"],
                mode="lines+markers",
                name=f"RBF γ={gamma}",
                line={"color": color, "width": 2},
                marker={"size": 8, "symbol": symbol},
            )
        )
    figure.update_xaxes(title="Regularization C")
    figure.update_yaxes(title="Mean training-fold balanced accuracy", range=[0, 1.03])
    return style_figure(figure, height=390)


def nearest_figure(neighbors: pd.DataFrame, samples: pd.DataFrame) -> go.Figure:
    labels = [samples.iloc[index]["sample_id"] for index in neighbors["original_index"]]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=neighbors["fidelity"],
            marker={"color": [CYAN if label == 0 else ORANGE for label in neighbors["label"]]},
            text=neighbors["fidelity"].map(lambda value: f"{value:.3f}"),
            textposition="outside",
            customdata=neighbors[["label"]],
            hovertemplate="%{x}<br>Fidelity %{y:.4f}<br>Class %{customdata[0]}<extra></extra>",
        )
    )
    figure.update_layout(showlegend=False)
    figure.update_xaxes(title="Nearest training states by fidelity")
    figure.update_yaxes(title="Squared inner product", range=[0, 1.08])
    return style_figure(figure, height=340)
