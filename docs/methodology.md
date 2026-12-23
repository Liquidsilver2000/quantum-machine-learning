# Methodology

## Decision and scope

The demonstration asks whether changing the depth of a small two-qubit feature map alters held-out classification and kernel similarities relative to a classical RBF SVM. It is a **CPU-only NumPy state-vector simulation** with no quantum hardware, runtime acceleration, or quantum-advantage claim.

The experiment separates deterministic data/state generation, training-only hyperparameter selection, final held-out evaluation, numerical kernel verification, and decision-boundary display.

## Synthetic data and split

`data/generate_data.py` wraps scikit-learn’s `make_moons` with a fixed seed. The default has 240 samples, two continuous features, binary labels balanced 120/120, and noise 0.22. There are no missing values or real measurements. Seed, scale, and noise controls are bounded.

`split_samples()` uses `train_test_split` with `test_size=0.25`, `random_state=seed`, and label stratification. The default has 180 training and 60 test samples, each with 90/30 positive-class counts. The same positional indices are used for every depth and for both model families. Test labels are not used in fitting or tuning.

## Two-qubit state-vector map

Each sample has features \(x=(x_1,x_2)\). Angles are bounded without learned preprocessing:

\[
a=\pi\tanh(x_1), \qquad b=\pi\tanh(x_2)
\]

The state begins as \(|00\rangle\), represented by the complex four-vector \((1,0,0,0)^T\). For layer \(\ell=0,\dots,d-1\):

\[
\theta_\ell=a+\ell(0.35ab), \qquad \phi_\ell=b-\ell(0.35ab)
\]

Local Ry rotations are applied to both qubits:

\[
R_y(\alpha)=\begin{bmatrix}
\cos(\alpha/2)&-\sin(\alpha/2)\\
\sin(\alpha/2)&\cos(\alpha/2)
\end{bmatrix}
\]

The four-dimensional local operation is \(R_y(\theta_\ell)\otimes R_y(\phi_\ell)\). CNOT then swaps the amplitudes at indices 2 and 3 (`|10⟩` and `|11⟩`). A controlled phase multiplies the `|11⟩` amplitude by:

\[
\exp\left(i\frac{(\ell+1)ab}{2}\right)
\]

The state is normalized after each layer. Depth is bounded from 1 through 3 in the app and 1 through 5 in the encoder. Every state has four complex amplitudes in the `|00⟩`, `|01⟩`, `|10⟩`, `|11⟩` basis. This is a fixed design choice, not a trained or physically optimized circuit.

## Fidelity kernel

For states \(\psi_i\) and \(\psi_j\), the kernel is the absolute squared inner product:

\[
K_{ij}=|\langle\psi_i|\psi_j\rangle|^2
\]

`fidelity_kernel(first, second)` computes `abs(first @ second.conj().T) ** 2`, then clips only tiny floating-point excursions to [0, 1]. If `second` is omitted, it computes the square training Gram matrix.

Shapes are:

- Training: 180 × 180 by default
- Test by train: 60 × 180 by default

The first dimension always belongs to the first state matrix, which prevents accidental train/test transposition.

### Numerical checks

Tests and the dashboard verify:

- Unit diagonal within tolerance
- Symmetry within tolerance
- Values in [0, 1]
- Positive semidefiniteness within eigenvalue tolerance
- Test-by-train shape
- State normalization within tolerance

Squared-inner-product kernels are PSD in exact arithmetic. Small negative eigenvalues around \(10^{-14}\) are floating-point roundoff, not evidence against the construction.

## Classifiers and training-only tuning

### Fidelity-kernel SVM

`SVC(kernel="precomputed")` fits on the training fidelity matrix. The candidate regularization values are C = 0.5, 1, 2, 5, and 10.

### Classical RBF SVM

The baseline pipeline is `StandardScaler` followed by `SVC(kernel="rbf")`. Candidates use the same C values and gamma = 0.5, 1.0, or `scale`. Scaling is fitted inside each fold, never on validation or test rows.

### Cross-validation

Both families use the same three `StratifiedKFold` splits of the **180 training samples**, with shuffling and the active seed. Every fold selects parameters using balanced accuracy on the held-out portion of that training fold. Test rows and labels are untouched.

Best parameters are selected independently for each model family. Ties prefer smaller C, then smaller numeric gamma, with `scale` last. Summary tables report mean training-fold balanced accuracy; the maximum is the best score.

The selected models are then fitted on all 180 training samples and evaluated once on the 60 held-out samples.

## Held-out metrics

### Balanced accuracy

For binary classes, balanced accuracy is the unweighted mean of recall for class 0 and class 1. It is the primary score because it gives each class equal importance even if a future dataset is imbalanced.

### Accuracy

Accuracy is the fraction of all held-out predictions that match the label. It is reported alongside balanced accuracy for transparency.

### Training-fold best score

The highest mean balanced accuracy across the tested parameter candidates, measured only on training folds. It is not a test metric.

### Confusion and per-class metrics

The dashboard displays 2 × 2 confusion matrices and precision, recall, F1, and support for each class and model. A selected test sample outlines its actual/predicted cell.

### Measured kernel-matrix time

`time.perf_counter()` measures the full training and test-by-train matrix multiplications in milliseconds. State encoding time is recorded separately. Timing excludes cross-validation, final fitting, and decision-grid generation. Values vary by environment and are not hardware benchmarks.

## Decision boundaries and selected samples

A fixed 60 × 60 display grid is predicted with each fitted model. For the fidelity model, grid states are encoded at the current depth and compared with training states. This visualization is not an additional evaluation split.

Test points use both colors and shapes; errors receive an orange x. The selected test sample receives a large orange diamond outline.

The fidelity heatmap contains the selected test row plus 11 test peers and the first 16 training states, making the rectangular test-by-train relationship visible. The selected row is outlined. A nearest-neighbor view ranks training rows by fidelity with ties resolved by training position. Amplitude tables show real, imaginary, and squared-magnitude components.

## Measured default scenarios

Settings: seed 42, 240 samples, noise 0.22, 180 training / 60 test, three stratified training folds.

| Method | Test balanced accuracy | Training-fold best | C | Gamma | Matrix time |
|---|---:|---:|---:|---|---:|
| Fidelity, depth 1 | 0.883333 | 0.888889 | 1.0 | Precomputed | 0.590130 ms |
| Fidelity, depth 3 | 0.766667 | 0.816667 | 2.0 | Precomputed | 0.476871 ms |
| Classical RBF | 0.950000 | 0.922222 | 0.5 | 1.0 | N/A |

Depth 1 produces seven held-out errors; depth 3 produces 14; the RBF model produces three. These values describe this fixed split and simulation only.

The default kernels have unit diagonal and symmetry within `4.45e-16`, values in [0, 1], minimum eigenvalues above `-3e-14`, and state-norm deviation below `2.23e-16`. Test-by-train shape is 60 × 180.

## Visible weak case

Depth 3 reduces both training-fold and held-out scores in this run. Additional rotations and entangling operations can alter similarities in ways that do not help this noisy two-moon geometry. The RBF reference performs better. This is a useful counterexample to “deeper is automatically better,” not a universal statement about circuits or a general quantum/classical ranking.

## Reproducibility and app boundaries

- Dataset generation is cached by seed, sample count, and noise.
- Each depth experiment is cached by the complete sample DataFrame and seed.
- Decision surfaces are cached separately by model and data/depth identity.
- Pending seed, scale, and noise controls apply only after **Generate fixed sample**.
- Depth changes reuse fixed samples and split; selection changes reuse models and surfaces.
- Reset restores seed 42, 240 samples, noise 0.22, depth 1, and default filters.
- CSV exports include test predictions, nearest fidelity, depth, and all complex amplitude components.
- JSON exports include settings, selected parameters, shapes, timing, and simulation limitations.

## Limitations

- No quantum hardware, hardware noise, shots, measurement statistics, hardware latency, speedup, or advantage is modeled.
- The feature map is one small design choice and may not suit the dataset.
- Two continuous features and 240 samples cannot support broad scalability or real-world claims.
- Training-fold scores and held-out scores measure different sets and should not be interpreted as identical quantities.
- Matrix timing is environment-dependent and excludes most computation.
- Numerical PSD checks use tolerance; exact zero is not required from floating-point eigen solvers.
- Decision boundaries are explanatory displays, not independent validation.
- Results cannot support deployment, business impact, or general quantum-versus-classical conclusions.
