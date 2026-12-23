"""Two-moon generation, split, and state-vector normalization checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate_two_moons
from src.preprocessing import (
    angles,
    encode_dataset,
    encode_sample,
    rotation_y,
    split_samples,
    state_norms,
    validate_samples,
)


def test_generation_is_reproducible(samples):
    repeated = generate_two_moons(seed=42, n_samples=240, noise=0.22)
    pd.testing.assert_frame_equal(samples, repeated)


def test_default_schema_balance_and_units(samples):
    assert len(samples) == 240
    assert samples["sample_id"].is_unique
    assert samples["label"].value_counts().to_dict() == {0: 120, 1: 120}
    assert samples["noise"].eq(0.22).all()
    assert np.isfinite(samples[["x1", "x2"]].to_numpy()).all()
    assert not samples.isna().any().any()


def test_seed_and_noise_change_samples(samples):
    changed_seed = generate_two_moons(seed=43, n_samples=240, noise=0.22)
    changed_noise = generate_two_moons(seed=42, n_samples=240, noise=0.35)
    assert not samples[["x1", "x2"]].equals(changed_seed[["x1", "x2"]])
    assert not samples[["x1", "x2"]].equals(changed_noise[["x1", "x2"]])
    assert samples["sample_id"].equals(changed_seed["sample_id"])


@pytest.mark.parametrize("seed", [0, 1_000_000])
def test_invalid_seed_is_rejected(seed):
    with pytest.raises(ValueError, match="seed must be between"):
        generate_two_moons(seed=seed)


@pytest.mark.parametrize("count", [119, 121, 1002])
def test_invalid_sample_count_is_rejected(count):
    with pytest.raises(ValueError, match="n_samples must be an even integer"):
        generate_two_moons(n_samples=count)


@pytest.mark.parametrize("noise", [0.0, 0.61])
def test_invalid_noise_is_rejected(noise):
    with pytest.raises(ValueError, match="noise must be between"):
        generate_two_moons(noise=noise)


def test_split_is_stratified_disjoint_and_reproducible(samples):
    first = split_samples(samples, seed=42)
    second = split_samples(samples, seed=42)
    assert len(first.train_indices) == 180
    assert len(first.test_indices) == 60
    assert set(first.train_indices).isdisjoint(first.test_indices)
    np.testing.assert_array_equal(first.train_indices, second.train_indices)
    np.testing.assert_array_equal(first.test_indices, second.test_indices)
    assert first.y_train.sum() == 90
    assert first.y_test.sum() == 30


def test_rotation_y_is_unitary():
    matrix = rotation_y(0.73)
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-12)


@pytest.mark.parametrize("depth", [1, 2, 3, 5])
def test_state_is_four_amplitude_complex_and_normalized(depth):
    state = encode_sample(np.array([0.3, -0.8]), depth=depth)
    assert state.shape == (4,)
    assert np.iscomplexobj(state)
    assert np.linalg.norm(state) == pytest.approx(1, abs=1e-12)
    assert np.isfinite(state).all()


def test_first_layer_matches_manual_angle_map():
    features = np.array([0.3, -0.8])
    first, second = angles(features)
    state = encode_sample(features, depth=1)
    product = np.array(
        [
            np.cos(first / 2) * np.cos(second / 2),
            np.cos(first / 2) * np.sin(second / 2),
            np.sin(first / 2) * np.cos(second / 2),
            np.sin(first / 2) * np.sin(second / 2),
        ],
        dtype=complex,
    )
    product[[2, 3]] = product[[3, 2]]
    product[3] *= np.exp(0.5j * first * second)
    np.testing.assert_allclose(state, product, atol=1e-12)


def test_depth_changes_state_but_preserves_normalization():
    one = encode_sample(np.array([0.4, 0.7]), depth=1)
    three = encode_sample(np.array([0.4, 0.7]), depth=3)
    assert not np.allclose(one, three)
    assert np.linalg.norm(one) == pytest.approx(1, abs=1e-12)
    assert np.linalg.norm(three) == pytest.approx(1, abs=1e-12)


def test_dataset_encoding_shape_and_norms():
    states = encode_dataset(np.array([[0.0, 0.0], [0.5, -0.2], [1.0, 1.0]]), depth=3)
    assert states.shape == (3, 4)
    np.testing.assert_allclose(state_norms(states), 1, atol=1e-12)


@pytest.mark.parametrize("depth", [0, 6])
def test_invalid_depth_is_rejected(depth):
    with pytest.raises(ValueError, match="Encoding depth must be between"):
        encode_sample(np.array([0.0, 0.0]), depth=depth)


def test_invalid_feature_shape_and_nonfinite_values_are_rejected():
    with pytest.raises(ValueError, match="exactly two finite features"):
        encode_sample(np.array([1.0]), depth=1)
    with pytest.raises(ValueError, match="exactly two finite features"):
        encode_sample(np.array([np.nan, 0.0]), depth=1)
    with pytest.raises(ValueError, match="shape"):
        encode_dataset(np.array([1.0, 2.0]), depth=1)


def test_validation_rejects_duplicate_ids_and_missing_values(samples):
    duplicate = samples.copy()
    duplicate.loc[0, "sample_id"] = duplicate.loc[1, "sample_id"]
    with pytest.raises(ValueError, match="must be unique"):
        validate_samples(duplicate)
    missing = samples.copy()
    missing.loc[0, "x1"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        validate_samples(missing)
