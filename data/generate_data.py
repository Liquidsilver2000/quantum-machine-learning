"""Generate deterministic fictional noisy two-moon samples."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_moons


def generate_two_moons(
    seed: int = 42,
    n_samples: int = 240,
    noise: float = 0.22,
) -> pd.DataFrame:
    """Create balanced two-class samples with two continuous features."""
    if not 1 <= seed <= 999_999:
        raise ValueError("seed must be between 1 and 999,999")
    if not 120 <= n_samples <= 1_000 or n_samples % 2:
        raise ValueError("n_samples must be an even integer between 120 and 1,000")
    if not 0.02 <= noise <= 0.60:
        raise ValueError("noise must be between 0.02 and 0.60")
    features, labels = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    return pd.DataFrame(
        {
            "sample_id": [f"Q{index:04d}" for index in range(1, n_samples + 1)],
            "x1": features[:, 0],
            "x2": features[:, 1],
            "label": labels.astype(int),
            "noise": float(noise),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--noise", type=float, default=0.22)
    parser.add_argument("--output", type=Path, default=Path("data/two_moons.csv"))
    args = parser.parse_args()
    samples = generate_two_moons(args.seed, args.samples, args.noise)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(args.output, index=False)
    print(f"Wrote {len(samples)} fictional two-moon samples to {args.output}")


if __name__ == "__main__":
    main()
