# Quantum Machine Learning

**Does adding layers to a two-qubit feature map improve classification on noisy two-moon data—and how does its fidelity kernel compare with a classical RBF SVM?**

This standalone Streamlit project implements a four-amplitude state-vector map in NumPy, a squared-inner-product fidelity kernel, and training-fold-tuned SVMs. The guided experiment compares **one versus three encoding layers** on identical splits with a classical RBF reference.

> **CPU-only state-vector simulation.** No quantum hardware, speedup, or quantum-advantage claim. Fictional data and educational analysis for Sital Nayee’s **Constellations of Intelligence** portfolio.

![Quantum Machine Learning dashboard](assets/screenshots/dashboard.png)

## Start with the guided experiment

1. Launch the populated dashboard and select **Open guided experiment** or **5 · Compare**.
2. Compare held-out balanced accuracy, best training-fold score, and measured kernel-matrix time at depths 1 and 3.
3. Open **3 · Analysis** and select a held-out sample to coordinate its decision-boundary outline, fidelity row, nearest training states, amplitudes, and confusion cells.
4. Inspect per-class metrics, tuning curves, and numerical checks in **4 · Evaluation**.
5. Export filtered test samples and complex amplitudes as CSV, plus reproducible settings as JSON.
6. Use **One-click default scenario** to restore seed 42, 240 samples, noise 0.22, and depth 1.

Only **Generate fixed sample** applies a new seed, scale, or noise. Depth changes reuse the fixed samples and split. Selection changes reuse cached models and decision surfaces.

## Reproducible default findings

Settings: **seed 42 · 240 balanced samples · noise 0.22 · 180 training / 60 held-out samples · three stratified training folds**.

| Method | Held-out balanced accuracy | Best training-fold score | Selected C | Gamma | Measured kernel-matrix time |
|---|---:|---:|---:|---|---:|
| Fidelity-kernel SVM, depth 1 | 0.883333 | 0.888889 | 1.0 | Precomputed fidelity | 0.590130 ms |
| Fidelity-kernel SVM, depth 3 | 0.766667 | 0.816667 | 2.0 | Precomputed fidelity | 0.476871 ms |
| Classical RBF SVM, identical split | 0.950000 | 0.922222 | 0.5 | 1.0 | N/A |

Timing values are one measured verification run on the project’s CPU environment, not benchmarks. Matrix time excludes state encoding, cross-validation, fitting, and decision grids. Deeper encoding changes state amplitudes but not the 180 × 180 and 60 × 180 matrix shapes, so timing does not establish a depth or hardware advantage.

**Reading:** depth 3 performs worse on this fixed run, both overall and in training-fold selection. The classical RBF model performs best on these noisy moons. More layers are not automatically better, and this dataset-specific result is not a general ranking of quantum and classical methods.

Numerical checks for the default kernels show:

- Unit diagonal within `4.45e-16`
- Symmetry error within `4.45e-16`
- Values within [0, 1]
- Minimum eigenvalues greater than `-3e-14` in magnitude terms (floating-point roundoff)
- Test-by-train shape **60 × 180**
- Maximum state-norm deviation below `2.23e-16`

Additional genuine captures: [guided experiment](assets/screenshots/experiment.png) and [mobile dashboard](assets/screenshots/mobile.png).

## Workflow

```mermaid
flowchart LR
    A[Inputs<br/>fixed two-moon samples] --> B[Preparation<br/>split + normalized states]
    B --> C[Analysis<br/>boundaries + fidelity + amplitudes]
    C --> D[Evaluation<br/>training-fold tuning + held-out scores]
    D --> E[Compare<br/>depth 1 vs 3 + exports]
    E -. selected test sample .-> C
    E -. explicit regeneration only .-> A
```

The preparation view exposes raw samples, state amplitudes, split sizes, norm deviations, kernel shapes, symmetry, bounds, and eigenvalue diagnostics. The analysis view links selected samples to both decision boundaries, the fidelity heatmap, nearest training states, and detailed amplitudes.

## Setup

Tested with **Python 3.11**, CPU only. No quantum SDK, external service, network runtime, external key, or sibling portfolio project is required. Versions are pinned in `requirements.txt`; test and notebook tools are pinned in `requirements-dev.txt`.

### Windows PowerShell

From the folder containing `quantum-machine-learning`:

```powershell
cd quantum-machine-learning
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Stop with `Ctrl+C`.

### Linux or macOS Bash

```bash
cd quantum-machine-learning
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m streamlit run app.py
```

Optional local CSV generation:

```bash
.venv/bin/python data/generate_data.py --seed 42 --samples 240 --noise 0.22
```

On PowerShell, use `.venv\Scripts\python.exe data/generate_data.py --seed 42 --samples 240 --noise 0.22`.

## Verification

Run from the project root after installing development requirements.

### PowerShell

```powershell
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
```

### Bash

```bash
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
```

Current verified suite: **62 tests passed**. Tests cover reproducibility, balanced data, stratified splits, state normalization, manual angle-map reference, depth variation, invalid inputs, unit diagonal, [0, 1] bounds, symmetry, positive semidefiniteness, test-by-train shape, independent tuning parameters, confusion matrices, decision grids, nearest states, filters, exports, chart structure, and Streamlit interactions.

### Notebook

`notebooks/exploratory_analysis.ipynb` imports the same local functions as the app. Its setup cell finds the project root whether the fresh kernel starts in the project root or `notebooks/`. Select the virtual environment’s Python 3.11 kernel in a Jupyter-compatible IDE and **Run All**. The notebook includes generation, state inspection, independent kernel calculations, training-fold tuning, scenario evaluation, required numerical checks, interpretation, and limitations.

## Directory guide

```text
quantum-machine-learning/
├── app.py                         Five-step Streamlit workflow and caches
├── .streamlit/config.toml         Local server and navy theme
├── data/generate_data.py          Deterministic noisy two-moon generator
├── src/
│   ├── preprocessing.py           Splitting, rotations, CNOT, controlled phase
│   ├── model.py                   Fidelity kernel, tuning, SVMs, decision grids
│   ├── evaluation.py              Held-out scores and kernel diagnostics
│   ├── visualization.py           Boundary, kernel, CV, confusion, neighbor charts
│   └── workflow.py                Reset, filters, CSV and JSON exports
├── notebooks/exploratory_analysis.ipynb
├── tests/                         Unit and Streamlit AppTest checks
├── assets/screenshots/            Genuine dashboard, experiment, mobile captures
├── docs/methodology.md            State map, kernel, tuning, metrics, limitations
├── docs/data_dictionary.md        Sample, state, kernel, result, export fields
├── requirements.txt               Pinned runtime dependencies
├── requirements-dev.txt           Pinned development dependencies
└── pyproject.toml                 Python, pytest, and Ruff configuration
```

## Documents

- [Methodology and metric definitions](docs/methodology.md)
- [Data dictionary](docs/data_dictionary.md)

## Limitations

- This is classical NumPy simulation, not quantum hardware. No advantage, hardware latency, noise resilience, or scaling claim is made.
- The state map is a fixed design choice, not a learned or physically optimized circuit.
- The small two-feature dataset cannot establish performance on images, text, high-dimensional data, or real quantum devices.
- Training-fold tuning does not make the held-out set a validation set; it remains untouched until final scoring.
- Tiny negative eigenvalues can arise from floating-point roundoff and are evaluated with tolerance.
- Measured matrix time is environment-dependent and excludes encoding, tuning, fitting, and display grids.
- Decision boundaries visualize model behavior; they are not another independent evaluation split.
- Depth 3’s weaker result is a visible weak case for this feature map and dataset, not a universal conclusion about deeper circuits.
