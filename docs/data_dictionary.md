# Data Dictionary

All samples and simulations are fictional and run locally on CPU. No quantum hardware or external service is used.

## Generated sample table

Returned by `data.generate_data.generate_two_moons(seed, n_samples, noise)`.

| Field | Type | Units / values | Description |
|---|---|---|---|
| `sample_id` | string | `Q0001` … | Unique sample identifier. Not a model feature. |
| `x1` | float | Continuous | First two-moon feature used by both models. |
| `x2` | float | Continuous | Second two-moon feature used by both models. |
| `label` | integer | 0 or 1 | Binary target class. Balanced by default. |
| `noise` | float | 0.02–0.60 | Generator noise value, repeated for reproducibility metadata. Default 0.22. |

Default generation creates 240 samples with 120 per class. App scales are 180, 240, and 360; the generator accepts even counts from 120 through 1,000. No values are missing, and both features must be finite.

## DataSplit object

`split_samples()` creates a `DataSplit` before tuning.

| Field | Type | Description |
|---|---|---|
| `train_indices` | integer array | Original positional training indices; 180 by default. |
| `test_indices` | integer array | Original positional held-out indices; 60 by default. |
| `x_train` | float array, 180 × 2 | Training features. |
| `x_test` | float array, 60 × 2 | Held-out features. |
| `y_train` | integer array, 180 | Training labels; 90 per class by default. |
| `y_test` | integer array, 60 | Held-out labels; 30 per class by default. |

The split is stratified by label and uses the active seed. Train and test indices are disjoint and identical across encoding depths and classifiers.

## State-vector fields

Each encoded sample is a complex NumPy vector with four amplitudes ordered as `|00⟩`, `|01⟩`, `|10⟩`, `|11⟩`.

| Concept | Type / units | Description |
|---|---|---|
| `train_states` | Complex array, 180 × 4 | Training state vectors at the selected depth. |
| `test_states` | Complex array, 60 × 4 | Held-out state vectors at the same depth. |
| `amplitude_i_real` | float | Real component of basis amplitude i in CSV exports. |
| `amplitude_i_imag` | float | Imaginary component of basis amplitude i in CSV exports. |
| `magnitude_squared` | float, 0–1 | `abs(amplitude_i) ** 2`; components sum to 1 within tolerance. |
| `state_norm` | float, near 1 | Euclidean norm after every encoding layer. |

Angles are `a = π tanh(x1)` and `b = π tanh(x2)`. Each layer applies local Ry rotations, CNOT, and a controlled phase, then normalizes. Depth is 1–3 in the app and 1–5 in the encoder.

## Fidelity-kernel fields

| Field | Shape / units | Description |
|---|---|---|
| `kernel_train` | 180 × 180, [0, 1] | Absolute squared inner products among training states. |
| `kernel_test` | 60 × 180, [0, 1] | Absolute squared inner products of test states (rows) against training states (columns). |
| `nearest_train_fidelity` | Float, [0, 1] | Maximum fidelity between one test sample and any training sample. |
| `fidelity` | Float, [0, 1] | Pairwise squared inner product used in nearest-neighbor displays. |

The first matrix dimension always corresponds to the first state matrix. Test-by-train shape is therefore 60 × 180 by default, not 180 × 60.

## Numerical diagnostics

| Field | Definition |
|---|---|
| `train_shape` | Shape of the square training Gram matrix. |
| `test_by_train_shape` | Shape of the rectangular test-by-train matrix. |
| `maximum_diagonal_deviation` | Maximum absolute difference between training diagonal values and 1. |
| `symmetry_error` | Maximum absolute difference between the training matrix and its transpose. |
| `minimum_value` | Smallest training-kernel value; should be ≥ 0. |
| `maximum_value` | Largest training-kernel value; should be ≤ 1. |
| `minimum_eigenvalue` | Smallest training-kernel eigenvalue; small negative roundoff is evaluated with tolerance. |
| `maximum_state_norm_deviation` | Largest absolute norm-minus-1 deviation across train and test states. |

## Experiment object

`train_experiment()` returns an `Experiment` with the split, states, matrices, models, tuning summaries, predictions, and timings.

| Field | Type | Description |
|---|---|---|
| `depth` | integer | Current encoding-layer count. |
| `quantum_model` | fitted precomputed-kernel `SVC` | Fidelity-kernel classifier. |
| `classical_model` | fitted pipeline | `StandardScaler` plus RBF SVM. |
| `quantum_cv` | DataFrame | Mean balanced accuracy by quantum C. |
| `classical_cv` | DataFrame | Mean balanced accuracy by RBF C and gamma. |
| `best_c` | float | Independently selected fidelity-kernel C. |
| `best_classical_c` | float | Independently selected classical RBF C. |
| `best_gamma` | float or `scale` | Selected RBF gamma. |
| `quantum_predictions` | integer array, 60 | Held-out fidelity-kernel predictions. |
| `classical_predictions` | integer array, 60 | Held-out RBF predictions. |
| `encoding_ms` | float, milliseconds | Measured train/test state encoding time. |
| `kernel_ms` | float, milliseconds | Measured train/test kernel-matrix multiplication time. |

Both model families use identical three stratified training folds. Test labels are not used during tuning.

## Tuning summary fields

| Field | Description |
|---|---|
| `C` | Candidate regularization value: 0.5, 1, 2, 5, or 10. |
| `gamma` | RBF candidate: 0.5, 1.0, or `scale`; absent for precomputed fidelity. |
| `balanced_accuracy` | Mean balanced accuracy across the three training folds. |

The best training-fold score is the maximum mean score. Held-out metrics are computed separately after fitting all training rows.

## Evaluation fields

| Field | Definition |
|---|---|
| `balanced_accuracy` | Unweighted mean of class recalls on held-out data. |
| `accuracy` | Fraction of all held-out predictions that match the label. |
| `cv_balanced_accuracy` | Best mean balanced accuracy across parameter candidates on training folds. |
| `precision`, `recall`, `f1`, `support` | Per-class held-out metrics for each model. |
| `confusion matrix` | 2 × 2 counts with true classes as rows and predictions as columns. |

## Nearest-training fields

| Field | Description |
|---|---|
| `train_position` | Positional row within the training state matrix. |
| `original_index` | Position in the original generated sample table. |
| `fidelity` | Squared inner product with the selected test state. |
| `label` | Training class label. |

Neighbors are sorted by descending fidelity with training-position tie-breaking.

## Application settings

| Setting | Allowed values / default | Meaning |
|---|---|---|
| `seed` | Integer 1–999,999; default 42 | Generator, split, fold, and model seed. Pending until explicit generation for data changes. |
| `n_samples` | App: 180, 240, 360; default 240 | Even sample count. Generator accepts 120–1,000. |
| `noise` | App: 0.10, 0.22, 0.35; default 0.22 | Two-moon noise. Generator accepts 0.02–0.60. |
| `depth` | Integer 1–3; default 1 | Encoding-layer count. Changes models, not fixed samples. |
| `selected_sample` | Held-out sample ID | Shared selection for boundaries, kernel, amplitudes, neighbors, and confusion cells. |
| `result_filter` | Seven named filters | Controls export rows. |

Filters are all test samples, quantum errors, classical errors, both correct, both wrong, class 0, and class 1.

## CSV export

`quantum_machine_learning_results.csv` includes:

- sample ID and original positional index
- x1, x2, and true label
- fidelity and RBF predictions
- nearest training fidelity and current depth
- real and imaginary components for all four amplitudes

Output is UTF-8 with a header and ten decimal places for floating-point values. Empty filters preserve the header.

## JSON export

`quantum_machine_learning_settings.json` contains:

- project and fictional-data disclosure
- explicit no-hardware/no-advantage notice
- active seed, sample count, noise, depth, selected sample, and filter
- train/test counts and independently selected C/gamma parameters
- encoding and kernel timings
- train and test-by-train shapes
- minimum eigenvalue
- state-map, kernel, tuning, baseline, and metric rules

It contains no credentials, personal paths, timestamps, external links, hardware records, or deployment history.
