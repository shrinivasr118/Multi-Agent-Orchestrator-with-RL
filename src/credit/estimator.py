"""Shapley and baseline credit estimator protocol."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class EstimateResult:
    """Output of a budgeted credit estimator."""

    credits: np.ndarray
    calls_used: int


class Estimator(Protocol):
    """Protocol for budgeted credit-assignment estimators."""

    def estimate(
        self,
        n_players: int,
        value_fn: Callable[[frozenset[int]], float],
        budget: int,
        rng: np.random.Generator,
    ) -> EstimateResult:
        """Estimate per-player credits within `budget` evaluations."""
        