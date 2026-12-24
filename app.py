"""Streamlit dashboard for CPU-only two-qubit kernel simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from data.generate_data import generate_two_moons
from src.evaluation import (
    balanced_scores,
    confusion_table,
    kernel_diagnostics,
    per_class_metrics,
    scenario_table,
)
from src.model import decision_surface, nearest_training, train_experiment
from src.visualization import (
    confusion_figure,
    cv_figure,
    data_figure,
    decision_figure,
    kernel_figure,
    nearest_figure,
)
from src.workflow import (
    DEFAULT_SETTINGS,
    RESULT_FILTERS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)

WORKFLOW_STEPS = ["1 · Inputs", "2 · Preparation", "3 · Analysis", "4 · Evaluation", "5 · Compare"]
st.set_page_config(
    page_title="Quantum Machine Learning", page_icon="◆", layout="wide", initial_sidebar_state="auto"
)
st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label {
    display:inline-flex;
    align-items:center;
    width:fit-content;
    max-width:100%;
    color:#42DCE8;
    background:rgba(66,220,232,.08);
    border:1px solid rgba(66,220,232,.35);
    border-radius:999px;
    padding:7px 16px;
    font-size:11px;
    line-height:1.4;
    font-weight:700;
    letter-spacing:1.25px;
    text-transform:uppercase;
    white-space:normal;
    overflow-wrap:anywhere;
    margin:0 0 20px;
}
h1 {
    color:#F8FAFC!important;
    font-size:clamp(24px,4vw,44px)!important;
    font-weight:800!important;
    line-height:1.18!important;
    margin:0 0 8px!important;
}
</style>""",unsafe_allow_html=True)
st.markdown(
    """
<style>
:root {
    --navy: #080C16; --panel: rgba(16, 24, 39, 0.84); --cyan: #42DCE8;
    --orange: #FFAD66; --heading: #F4F8FB; --muted: #A9BACA;
    --border: rgba(66, 220, 232, 0.22);
}
.stApp { background: var(--navy); color: var(--heading); }
[data-testid="stMainBlockContainer"] { max-width: 1500px; padding-top: 2rem; padding-bottom: 4rem; }
[data-testid="stSidebar"] { background: #0C1320; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 1rem; }
html, body, [class*="css"] {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 16px; line-height: 1.6;
}
h1, h2, h3 { color: var(--heading); letter-spacing: -0.025em; line-height: 1.15; }
h1 { font-size: clamp(2.15rem, 4vw, 4.25rem); max-width: 980px; margin-bottom: 0.7rem; }
h2 { font-size: clamp(1.55rem, 2.3vw, 2.15rem); margin-top: 1.4rem; }
h3 { font-size: 1.15rem; }
p, li { color: #C5D1DD; }
.simulation-label {
    display: inline-block; color: var(--cyan); border: 1px solid var(--border); border-radius: 999px;
    padding: 0.25rem 0.72rem; font-size: 0.77rem; font-weight: 700;
    letter-spacing: 0.09em; text-transform: uppercase; margin-bottom: 1.25rem;
}
.lede { font-size: 1.16rem; max-width: 790px; color: #C5D1DD; }
.action-note { color: var(--cyan); font-weight: 650; margin: 0.5rem 0 1.4rem; }
.run-stamp {
    color: var(--muted); font-size: 0.84rem; font-variant-numeric: tabular-nums;
    border-top: 1px solid var(--border); padding-top: 0.9rem; margin-top: 1.5rem;
}
[data-testid="stMetric"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.1rem; min-height: 142px;
}
[data-testid="stMetricLabel"] { color: #B7C6D4; font-size: 0.88rem; }
[data-testid="stMetricValue"] { color: var(--heading); font-size: 2rem; font-variant-numeric: tabular-nums; }
[data-testid="stMetricDelta"] { font-size: 0.78rem; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
}
[data-testid="stPlotlyChart"] { padding: 0.3rem; overflow: hidden; }
[data-testid="stExpander"] { padding: 0 0.7rem; }
[data-testid="stRadio"] > div { gap: 0.45rem; }
[data-testid="stRadio"] label {
    background: rgba(16, 24, 39, 0.72); border: 1px solid transparent;
    padding: 0.55rem 0.8rem; border-radius: 8px;
}
[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--cyan); background: rgba(66, 220, 232, 0.09);
}
.stButton button, .stDownloadButton button {
    min-height: 44px; border-radius: 8px; border: 1px solid var(--border);
    background: #132333; color: var(--heading); font-weight: 650;
    transition: background-color 160ms ease-out, border-color 160ms ease-out;
}
.stButton button:hover, .stDownloadButton button:hover {
    background: #193142; border-color: var(--cyan); color: var(--heading);
}
.stButton button[kind="primary"] { background: var(--cyan); color: #071217; }
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span { color: #071217; }
.stButton button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover p,
.stButton button[kind="primary"]:hover span { background: #7BE8F0; color: #071217; }
button:focus-visible, a:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--cyan) !important; outline-offset: 3px !important;
}
[role="dialog"] { max-height: 86vh; overflow-y: auto; }
.decision-callout {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.2rem; margin: 0.5rem 0 1rem;
}
.decision-callout strong { color: var(--heading); }
hr { border-color: var(--border) !important; }
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] { padding: 4.5rem 0.85rem 3rem; }
    [data-testid="stHorizontalBlock"] { flex-direction: column; }
    [data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important; }
    [data-testid="stRadio"] > div { flex-direction: row; flex-wrap: wrap; gap: 0.35rem; }
    [data-testid="stRadio"] label { padding: 0.45rem 0.6rem; }
    h1 { font-size: 2rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important; transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Generating fixed noisy two-moon samples…")
def load_dataset(seed: int, n_samples: int, noise: float):
    return generate_two_moons(seed=seed, n_samples=n_samples, noise=noise)


@st.cache_data(show_spinner="Encoding states and tuning both classifiers on training folds…")
def evaluate_depth(samples: pd.DataFrame, depth: int, seed: int):
    return train_experiment(samples, depth=depth, seed=seed)


@st.cache_data(show_spinner="Computing the fixed decision surface…")
def cached_surface(_experiment, method: str, identity: tuple):
    del identity
    return decision_surface(_experiment, method=method, grid_size=60)


def open_compare() -> None:
    st.session_state.workflow = "5 · Compare"


def open_analysis() -> None:
    st.session_state.workflow = "3 · Analysis"


def open_case() -> None:
    st.session_state.show_case = True


def close_case() -> None:
    st.session_state.show_case = False


def generate_sample() -> None:
    st.session_state.active_seed = int(st.session_state.seed_input)
    st.session_state.active_samples = int(st.session_state.samples_input)
    st.session_state.active_noise = float(st.session_state.noise_input)
    st.session_state.selected_sample = None


def restore_default_scenario() -> None:
    defaults = reset_settings()
    st.session_state.active_seed = defaults["seed"]
    st.session_state.active_samples = defaults["n_samples"]
    st.session_state.active_noise = defaults["noise"]
    st.session_state.seed_input = defaults["seed"]
    st.session_state.samples_input = defaults["n_samples"]
    st.session_state.noise_input = defaults["noise"]
    st.session_state.depth = defaults["depth"]
    st.session_state.workflow = "5 · Compare"
    st.session_state.result_filter = defaults["result_filter"]
    st.session_state.selected_sample = None


def reset_all() -> None:
    restore_default_scenario()
    st.session_state.workflow = DEFAULT_SETTINGS["workflow"]
    st.session_state.show_case = False


for key, value in (
    ("active_seed", DEFAULT_SETTINGS["seed"]),
    ("active_samples", DEFAULT_SETTINGS["n_samples"]),
    ("active_noise", DEFAULT_SETTINGS["noise"]),
    ("workflow", DEFAULT_SETTINGS["workflow"]),
    ("result_filter", DEFAULT_SETTINGS["result_filter"]),
    ("show_case", False),
    ("selected_sample", None),
):
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.markdown("### Experiment controls")
    st.caption("Samples change only when you explicitly generate a sample.")
    st.number_input("Random seed", min_value=1, max_value=999_999, value=42, key="seed_input")
    st.selectbox(
        "Dataset scale",
        options=[180, 240, 360],
        index=1,
        format_func=lambda value: f"{value} samples",
        key="samples_input",
    )
    st.selectbox(
        "Two-moon noise",
        options=[0.10, 0.22, 0.35],
        index=1,
        format_func=lambda value: f"{value:.2f}",
        key="noise_input",
    )
    st.button("Generate fixed sample", on_click=generate_sample, width="stretch")
    st.divider()
    st.slider(
        "Encoding depth",
        min_value=1,
        max_value=3,
        value=1,
        step=1,
        key="depth",
        help="Number of Ry + CNOT + controlled-phase layers in the NumPy state-vector map.",
    )
    st.button(
        "One-click default scenario",
        on_click=restore_default_scenario,
        width="stretch",
        help="Restore seed 42, 240 samples, noise 0.22, and depth 1.",
    )
    st.button("Reset everything", on_click=reset_all, width="stretch")
    st.divider()
    st.caption(
        "CPU NumPy state-vector simulation only. No quantum hardware, runtime speedup, "
        "or quantum-advantage claim."
    )

samples = load_dataset(
    int(st.session_state.active_seed),
    int(st.session_state.active_samples),
    float(st.session_state.active_noise),
)
depth = int(st.session_state.depth)
experiment = evaluate_depth(samples, depth, int(st.session_state.active_seed))
one_layer = experiment if depth == 1 else evaluate_depth(samples, 1, int(st.session_state.active_seed))
three_layer = experiment if depth == 3 else evaluate_depth(samples, 3, int(st.session_state.active_seed))
alternative_depth = 3 if depth == 1 else 1
alternative = three_layer if depth == 1 else one_layer
scores = balanced_scores(experiment)
alternative_scores = balanced_scores(alternative)
diagnostics = kernel_diagnostics(experiment)
identity = (
    int(st.session_state.active_seed),
    int(st.session_state.active_samples),
    float(st.session_state.active_noise),
    depth,
)
split = experiment.split
test_samples = samples.iloc[split.test_indices].copy().reset_index(drop=True)
test_samples["original_index"] = split.test_indices
test_samples["test_position"] = np.arange(len(test_samples))
disagreements = test_samples.index[
    (experiment.quantum_predictions != experiment.classical_predictions)
].tolist()
if st.session_state.selected_sample not in set(test_samples["sample_id"]):
    default_position = disagreements[0] if disagreements else 0
    st.session_state.selected_sample = str(test_samples.iloc[default_position]["sample_id"])
selected_id = str(st.session_state.selected_sample)
selected_position = int(test_samples.index[test_samples["sample_id"] == selected_id][0])
selected_original = int(split.test_indices[selected_position])
selected = test_samples.iloc[selected_position]
selected_quantum = int(experiment.quantum_predictions[selected_position])
selected_classical = int(experiment.classical_predictions[selected_position])
neighbors = nearest_training(experiment, selected_position, count=3)

export_frame = test_samples.copy()
export_frame["quantum_prediction"] = experiment.quantum_predictions
export_frame["classical_prediction"] = experiment.classical_predictions
export_frame["nearest_train_fidelity"] = experiment.kernel_test.max(axis=1)
export_frame["depth"] = depth
selected_state = experiment.test_states[selected_position]
for index in range(4):
    export_frame[f"amplitude_{index}_real"] = experiment.test_states[:, index].real
    export_frame[f"amplitude_{index}_imag"] = experiment.test_states[:, index].imag


def scenario_display(scenarios: pd.DataFrame) -> pd.DataFrame:
    display = scenarios.copy()
    for column in ("balanced_accuracy", "accuracy", "cv_balanced_accuracy"):
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    display["kernel_ms"] = display["kernel_ms"].map(
        lambda value: "N/A" if not np.isfinite(value) else f"{value:.3f}"
    )
    display["depth"] = display["depth"].map(lambda value: "—" if not np.isfinite(value) else str(int(value)))
    display.columns = [
        "Method",
        "Depth",
        "Test BA",
        "Accuracy",
        "Train-fold BA",
        "Kernel ms",
        "C",
        "Gamma",
    ]
    return display


@st.dialog("Quantum Machine Learning · Case study", width="large", on_dismiss=close_case)
def show_case_study() -> None:
    st.markdown("## Executive summary")
    st.write(
        f"This CPU-only educational simulation asks whether adding encoding layers improves a "
        f"two-qubit fidelity-kernel SVM. At depth {depth}, held-out balanced accuracy is "
        f"{scores['quantum_balanced_accuracy']:.3f}; the classical RBF baseline reaches "
        f"{scores['classical_balanced_accuracy']:.3f}. The {experiment.kernel_test.shape[0]} × "
        f"{experiment.kernel_test.shape[1]} test-by-train kernel took {experiment.kernel_ms:.3f} ms "
        "to compute in this run."
    )
    st.markdown("## Problem")
    st.write(
        "A deeper feature map can create different similarities, but more layers do not guarantee "
        "better generalization. The experiment compares one and three layers at fixed noise, with "
        "identical splits and training-fold tuning for both model families."
    )
    st.markdown("## Data")
    st.write(
        f"Seed {st.session_state.active_seed} generated {len(samples)} balanced two-moon samples "
        f"with noise {st.session_state.active_noise:.2f}. The stratified split reserves "
        f"{len(split.train_indices)} samples for training and {len(split.test_indices)} for testing. "
        "No missing values or real measurements are present."
    )
    st.markdown("## Method")
    st.write(
        "Each feature pair becomes a normalized four-amplitude state through Ry angle rotations, "
        "CNOT, and a controlled phase. Fidelity is the absolute squared inner product. The SVM "
        "uses a precomputed kernel. The classical pipeline uses StandardScaler and RBF SVM. "
        "Three stratified training folds select C for each model and gamma for the RBF model."
    )
    st.markdown("## Measured results")
    comparison = scenario_table([one_layer, three_layer, experiment], depth)
    display = comparison[
        ["method", "balanced_accuracy", "cv_balanced_accuracy", "kernel_ms", "C", "gamma"]
    ].copy()
    for column in ("balanced_accuracy", "cv_balanced_accuracy"):
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    display["kernel_ms"] = display["kernel_ms"].map(
        lambda value: "N/A" if not np.isfinite(value) else f"{value:.3f}"
    )
    display.columns = ["Method", "Test balanced accuracy", "Training-fold best", "Kernel ms", "C", "Gamma"]
    st.dataframe(display, hide_index=True, width="stretch")
    st.markdown("## Limitations")
    st.write(
        "This is a small classical NumPy simulation, not quantum hardware. It cannot demonstrate "
        "quantum advantage, hardware latency, noise resilience, or scaling. Kernel timing excludes "
        "state encoding and tuning. Decision boundaries are display grids, not another test split."
    )
    st.markdown("## Guided experiment")
    st.write(
        f"Compare depths 1 and 3 on the same fixed data. Selected sample {selected_id} has true "
        f"class {selected['label']}, quantum prediction {selected_quantum}, and RBF prediction "
        f"{selected_classical}. Its outline, fidelity row, nearest states, and confusion cells "
        "share the same selection."
    )
    if st.button("Close case study", type="primary"):
        close_case()
        st.rerun()


if st.session_state.show_case:
    show_case_study()

st.markdown(
    '<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>',
    unsafe_allow_html=True,
)
st.title("Quantum Machine Learning")
header_left, header_right = st.columns([3.2, 1.1], vertical_alignment="center")
with header_left:
    st.markdown(
        '<p class="lede">Explore an encoding decision: does a deeper two-qubit feature map change '
        "which samples are classified correctly, and how does its kernel compare with a classical RBF?</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="action-note">First action → compare one and three encoding layers.</p>',
        unsafe_allow_html=True,
    )
with header_right:
    st.button("View Case Study", on_click=open_case, width="stretch")
    st.button("Open guided experiment", on_click=open_compare, type="primary", width="stretch")

st.radio("Workflow", WORKFLOW_STEPS, horizontal=True, key="workflow", label_visibility="collapsed")
st.markdown(
    f'<div class="run-stamp">Fixed samples · seed {st.session_state.active_seed} · '
    f"{len(samples)} records · noise {st.session_state.active_noise:.2f} · depth {depth} · "
    f"{selected_id} · simulation only</div>",
    unsafe_allow_html=True,
)
workflow = st.session_state.workflow

if workflow == "1 · Inputs":
    st.subheader("Held-out results at a glance")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Fidelity balanced accuracy",
        f"{scores['quantum_balanced_accuracy']:.3f}",
        delta=(
            f"{scores['quantum_balanced_accuracy'] - alternative_scores['quantum_balanced_accuracy']:+.3f} "
            f"vs depth {alternative_depth}"
        ),
        delta_color="off",
    )
    kpi2.metric(
        "Classical RBF balanced accuracy",
        f"{scores['classical_balanced_accuracy']:.3f}",
        delta=(
            f"{scores['classical_balanced_accuracy'] - scores['quantum_balanced_accuracy']:+.3f} vs fidelity"
        ),
        delta_color="off",
    )
    kpi3.metric(
        "Kernel computation time",
        f"{experiment.kernel_ms:.3f} ms",
        delta=f"{experiment.kernel_ms - alternative.kernel_ms:+.3f} ms vs depth {alternative_depth}",
        delta_color="off",
    )
    kpi4.metric(
        "Best training-fold score",
        f"{scores['quantum_cv_best']:.3f}",
        delta=(
            f"{scores['quantum_cv_best'] - alternative_scores['quantum_cv_best']:+.3f} "
            f"vs depth {alternative_depth}"
        ),
        delta_color="off",
    )
    st.subheader("Decision boundary and fidelity kernel")
    quantum_surface = cached_surface(experiment, "quantum", (*identity, "quantum"))
    st.plotly_chart(decision_figure(experiment, samples, "quantum", selected_original, quantum_surface))
    st.plotly_chart(kernel_figure(experiment, selected_position))
    st.markdown(
        f"**How to read this:** the selected sample is {selected_id}. Its true class is "
        f"{selected['label']}, the fidelity model predicts {selected_quantum}, and RBF predicts "
        f"{selected_classical}. The heatmap shows its test-by-train row plus 11 test peers and "
        "16 training states. Values are squared inner products in [0, 1]."
    )
    with st.expander("Table alternative · selected fidelity row"):
        fidelity_row = pd.DataFrame(
            {
                "train_original_index": split.train_indices,
                "fidelity": experiment.kernel_test[selected_position],
                "label": split.y_train,
            }
        ).sort_values("fidelity", ascending=False)
        st.dataframe(fidelity_row.head(20), hide_index=True, width="stretch")
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Selected test errors")
        display = test_samples.copy()
        display["quantum_prediction"] = experiment.quantum_predictions
        display["classical_prediction"] = experiment.classical_predictions
        display["nearest_fidelity"] = experiment.kernel_test.max(axis=1)
        st.dataframe(
            display[
                ["sample_id", "label", "quantum_prediction", "classical_prediction", "nearest_fidelity"]
            ].head(12),
            hide_index=True,
            width="stretch",
        )
    with right:
        st.subheader("Selected sample")
        st.write(
            f"**{selected_id}** · x1 {selected['x1']:.3f} · x2 {selected['x2']:.3f} · "
            f"true {selected['label']} · fidelity {selected_quantum} · RBF {selected_classical}."
        )
        st.write(
            f"State norm: {np.linalg.norm(selected_state):.6f}. "
            f"Nearest training fidelity: {neighbors['fidelity'].max():.4f}."
        )
        st.button("Inspect states, boundaries, and neighbors", on_click=open_analysis)

elif workflow == "2 · Preparation":
    st.subheader("Inputs → split, states, and kernel checks")
    st.write(
        "Splitting occurs before tuning. The four-amplitude map is deterministic and has no "
        "learned preprocessing; RBF scaling is fitted inside each training fold and again "
        "on training data only."
    )
    st.dataframe(samples.head(15), hide_index=True, width="stretch")
    quality_left, quality_right = st.columns([1, 1.35])
    with quality_left:
        st.markdown("### Data and numerical checks")
        checks = pd.DataFrame(
            [
                {"Check": "Samples", "Value": len(samples)},
                {
                    "Check": "Class 0 / class 1",
                    "Value": f"{(samples.label == 0).sum()} / {(samples.label == 1).sum()}",
                },
                {"Check": "Train / test", "Value": f"{len(split.train_indices)} / {len(split.test_indices)}"},
                {"Check": "State amplitudes per sample", "Value": 4},
                {"Check": "Kernel train shape", "Value": str(diagnostics["train_shape"])},
                {"Check": "Kernel test-by-train shape", "Value": str(diagnostics["test_by_train_shape"])},
                {
                    "Check": "Maximum norm deviation",
                    "Value": f"{diagnostics['maximum_state_norm_deviation']:.2e}",
                },
                {
                    "Check": "Maximum diagonal deviation",
                    "Value": f"{diagnostics['maximum_diagonal_deviation']:.2e}",
                },
                {"Check": "Symmetry error", "Value": f"{diagnostics['symmetry_error']:.2e}"},
                {"Check": "Minimum eigenvalue", "Value": f"{diagnostics['minimum_eigenvalue']:.2e}"},
            ]
        ).astype(str)
        st.dataframe(checks, hide_index=True, width="stretch")
        st.caption("Tiny negative eigenvalues are floating-point roundoff; PSD is checked within tolerance.")
    with quality_right:
        st.plotly_chart(data_figure(samples))
    st.markdown("### Actual encoded amplitudes for the selected sample")
    amplitude_table = pd.DataFrame(
        {
            "amplitude": ["|00⟩", "|01⟩", "|10⟩", "|11⟩"],
            "real": selected_state.real,
            "imaginary": selected_state.imag,
            "magnitude_squared": np.abs(selected_state) ** 2,
        }
    )
    st.dataframe(amplitude_table, hide_index=True, width="stretch")
    st.info(
        "Modeling assumption: the chosen angle/entangling map produces useful similarities "
        "for this dataset. It is a simulation design choice, not a physically trained circuit "
        "or evidence of advantage. Tiny numerical deviations are evaluated with explicit tolerances."
    )

elif workflow == "3 · Analysis":
    st.subheader("Analysis → selected sample, boundaries, and fidelities")
    st.write(
        "Select a held-out sample. Its decision-boundary outline, kernel row, nearest states, "
        "amplitudes, and confusion-matrix cells stay coordinated."
    )
    st.selectbox(
        "Selected held-out sample",
        options=test_samples["sample_id"].tolist(),
        index=selected_position,
        format_func=lambda value: (
            f"{value} · true {test_samples.loc[test_samples.sample_id == value, 'label'].iloc[0]} · "
            f"Q {experiment.quantum_predictions[test_samples.index[test_samples.sample_id == value][0]]} · "
            f"R {experiment.classical_predictions[test_samples.index[test_samples.sample_id == value][0]]}"
        ),
        key="selected_sample",
    )
    selected_id = str(st.session_state.selected_sample)
    selected_position = int(test_samples.index[test_samples["sample_id"] == selected_id][0])
    selected_original = int(split.test_indices[selected_position])
    selected = test_samples.iloc[selected_position]
    selected_quantum = int(experiment.quantum_predictions[selected_position])
    selected_classical = int(experiment.classical_predictions[selected_position])
    neighbors = nearest_training(experiment, selected_position, count=3)
    selected_state = experiment.test_states[selected_position]
    st.markdown(
        f"<div class='decision-callout'><strong>{selected_id}</strong> · test row {selected_position}<br>"
        f"x1 · <strong>{selected['x1']:.4f}</strong> · x2 · <strong>{selected['x2']:.4f}</strong><br>"
        f"True · <strong>{selected['label']}</strong> · Fidelity prediction · "
        f"<strong>{selected_quantum}</strong> · RBF prediction · <strong>{selected_classical}</strong><br>"
        f"State norm · <strong>{np.linalg.norm(selected_state):.6f}</strong> · "
        f"Nearest fidelity · <strong>{neighbors['fidelity'].max():.4f}</strong></div>",
        unsafe_allow_html=True,
    )
    quantum_surface = cached_surface(experiment, "quantum", (*identity, "quantum"))
    classical_surface = cached_surface(experiment, "classical", (*identity, "classical"))
    boundary_left, boundary_right = st.columns(2)
    with boundary_left:
        st.markdown("### Fidelity-kernel boundary")
        st.plotly_chart(decision_figure(experiment, samples, "quantum", selected_original, quantum_surface))
    with boundary_right:
        st.markdown("### Classical RBF boundary")
        st.plotly_chart(
            decision_figure(experiment, samples, "classical", selected_original, classical_surface)
        )
    st.plotly_chart(kernel_figure(experiment, selected_position))
    neighbor_left, detail_right = st.columns([1.1, 1])
    with neighbor_left:
        st.markdown("### Nearest training states")
        st.plotly_chart(nearest_figure(neighbors, samples))
    with detail_right:
        st.markdown("### Selected state amplitudes")
        amplitude_table = pd.DataFrame(
            {
                "amplitude": ["|00⟩", "|01⟩", "|10⟩", "|11⟩"],
                "real": selected_state.real,
                "imaginary": selected_state.imag,
                "magnitude_squared": np.abs(selected_state) ** 2,
            }
        )
        st.dataframe(amplitude_table, hide_index=True, width="stretch")
        st.dataframe(neighbors, hide_index=True, width="stretch")
    with st.expander("Table alternative · test predictions"):
        display = test_samples[["sample_id", "x1", "x2", "label"]].copy()
        display["quantum_prediction"] = experiment.quantum_predictions
        display["classical_prediction"] = experiment.classical_predictions
        st.dataframe(display, hide_index=True, width="stretch")

elif workflow == "4 · Evaluation":
    st.subheader("Evaluation → held-out scores, tuning, and numerical validity")
    st.write(
        "Both classifiers use identical train/test indices and three training folds. "
        "Held-out labels are reserved for final reporting. Kernel timing covers only matrix multiplication, "
        "not encoding, tuning, or decision grids."
    )
    scenarios = scenario_table([one_layer, three_layer, experiment], depth)
    st.dataframe(scenario_display(scenarios), hide_index=True, width="stretch")
    st.plotly_chart(cv_figure(experiment))
    confusion_left, confusion_right = st.columns(2)
    with confusion_left:
        st.markdown("### Fidelity confusion matrix")
        st.plotly_chart(
            confusion_figure(confusion_table(experiment, "quantum"), int(selected["label"]), selected_quantum)
        )
        quantum_class = per_class_metrics(experiment, "quantum")
        st.dataframe(quantum_class, hide_index=True, width="stretch")
    with confusion_right:
        st.markdown("### Classical RBF confusion matrix")
        st.plotly_chart(
            confusion_figure(
                confusion_table(experiment, "classical"), int(selected["label"]), selected_classical
            )
        )
        classical_class = per_class_metrics(experiment, "classical")
        st.dataframe(classical_class, hide_index=True, width="stretch")
    st.subheader("A case where the method performs poorly")
    errors = int((experiment.quantum_predictions != split.y_test).sum())
    st.write(
        f"The current fidelity model makes **{errors} held-out errors**. The deeper three-layer "
        "scenario is worse in this default run, showing that additional rotations and entangling "
        "gates can change similarities without improving them. A classical RBF model performs "
        "better on these noisy moons. This is a dataset-specific limitation—not a general ranking "
        "of quantum and classical methods, and certainly not evidence of quantum advantage."
    )
    st.markdown("### Numerical diagnostics")
    st.dataframe(pd.DataFrame([diagnostics]).astype(str), hide_index=True, width="stretch")

elif workflow == "5 · Compare":
    st.subheader("Guided experiment → one versus three encoding layers")
    st.write(
        "Both scenarios reuse the same samples, stratified split, and training folds. "
        "Only the state-vector depth changes. The classical RBF reference remains on the identical split."
    )
    st.button(
        "Run the one-click default scenario",
        on_click=restore_default_scenario,
        type="primary",
        help="Seed 42 · 240 samples · noise 0.22 · depth 1",
    )
    scenarios = scenario_table([one_layer, three_layer, experiment], depth)
    st.dataframe(scenario_display(scenarios), hide_index=True, width="stretch")
    at_01 = scenarios.loc[scenarios["depth"] == 1].iloc[0]
    at_03 = scenarios.loc[scenarios["depth"] == 3].iloc[0]
    st.markdown(
        f"**Plain-language reading:** moving from one to three layers changes held-out balanced "
        f"accuracy from **{at_01['balanced_accuracy']:.3f}** to **{at_03['balanced_accuracy']:.3f}**, "
        f"and the best training-fold score from **{at_01['cv_balanced_accuracy']:.3f}** to "
        f"**{at_03['cv_balanced_accuracy']:.3f}**. More depth is not automatically better. "
        "The measured matrix time is reported separately and cannot support a speedup claim."
    )
    current_settings = {
        "seed": int(st.session_state.active_seed),
        "n_samples": int(st.session_state.active_samples),
        "noise": float(st.session_state.active_noise),
        "depth": depth,
    }
    changes = settings_changes(current_settings)
    if changes:
        st.info(
            "Settings changed from the default scenario:\n" + "\n".join(f"- {change}" for change in changes)
        )
    else:
        st.success("No settings changed: seed 42, 240 samples, noise 0.22, and one encoding layer.")
    st.markdown("### Selected sample across encoding depths")
    rows = []
    scenario_map = {1: one_layer, 3: three_layer, depth: experiment}
    for scenario_depth in sorted({1, 3, depth}):
        scenario = scenario_map[scenario_depth]
        position = int(split.test_indices.tolist().index(selected_original))
        rows.append(
            {
                "Depth": scenario_depth,
                "Sample": selected_id,
                "True class": int(selected["label"]),
                "Fidelity prediction": int(scenario.quantum_predictions[position]),
                "RBF prediction": int(scenario.classical_predictions[position]),
                "Nearest fidelity": f"{scenario.kernel_test[position].max():.4f}",
                "State norm": f"{np.linalg.norm(scenario.test_states[position]):.6f}",
            }
        )
    st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, width="stretch")
    st.subheader("Export the current test results")
    st.selectbox("Filter test samples", RESULT_FILTERS, key="result_filter")
    filtered = filter_results(export_frame, st.session_state.result_filter)
    if filtered.empty:
        st.info("No records match this filter. Choose another filter; an empty CSV keeps its header.")
    st.write(
        f"**{len(filtered):,} test samples** ready to export. "
        f"Predictions and amplitudes reflect depth {depth}."
    )
    export_settings = {
        **current_settings,
        "selected_sample": selected_id,
        "result_filter": st.session_state.result_filter,
        "train_samples": len(split.train_indices),
        "test_samples": len(split.test_indices),
        "quantum_C": experiment.best_c,
        "classical_C": experiment.best_classical_c,
        "classical_gamma": experiment.best_gamma,
        "kernel_ms": experiment.kernel_ms,
        "encoding_ms": experiment.encoding_ms,
        "kernel_train_shape": list(experiment.kernel_train.shape),
        "kernel_test_by_train_shape": list(experiment.kernel_test.shape),
        "minimum_eigenvalue": diagnostics["minimum_eigenvalue"],
    }
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download filtered test samples · CSV",
        data=results_to_csv(filtered),
        file_name="quantum_machine_learning_results.csv",
        mime="text/csv",
        width="stretch",
    )
    json_col.download_button(
        "Download reproducible settings · JSON",
        data=settings_to_json(export_settings),
        file_name="quantum_machine_learning_settings.json",
        mime="application/json",
        width="stretch",
    )
    with st.expander("Preview exported rows"):
        st.dataframe(filtered.head(25), hide_index=True, width="stretch")

st.markdown("---")
st.caption(
    "Sital Nayee · Constellations of Intelligence · Quantum Machine Learning. "
    "CPU NumPy simulation only; no quantum hardware, advantage, performance-generalization, "
    "or deployment claims."
)
