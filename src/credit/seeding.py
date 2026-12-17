"""Deterministic seeding utilities for Python and NumPy."""

from __future__ import annotations

import random

import numpy as np


def seed_everything(seed: int) -> np.random.Generator:
    """Seed Python's `random` and NumPy's legacy RNG, and return a Generator.

    Args:
        seed: Non-negative 32-bit integer seed.

    Returns:
        A seeded `numpy.random.Generator` instance.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < 2**32):
        raise ValueError(f"seed must be an int in [0, 2**32 - 1], got {seed!r}")

    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)