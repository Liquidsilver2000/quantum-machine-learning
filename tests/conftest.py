"""Shared deterministic fixtures for quantum-ML tests."""

from __future__ import annotations

import pytest

from data.generate_data import generate_two_moons
from src.model import train_experiment


@pytest.fixture(scope="session")
def samples():
    return generate_two_moons(seed=42, n_samples=240, noise=0.22)


@pytest.fixture(scope="session")
def experiment1(samples):
    return train_experiment(samples, depth=1, seed=42)


@pytest.fixture(scope="session")
def experiment3(samples):
    return train_experiment(samples, depth=3, seed=42)
