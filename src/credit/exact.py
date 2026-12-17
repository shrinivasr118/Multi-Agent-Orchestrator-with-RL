"""Exact Shapley value and leave-one-out credit baselines."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


def _validate_n_players(n_players: int) -> None:
    if isinstance(n_players, bool) or not isinstance(n_players, int) or n_players < 0:
        raise ValueError(f"n_players must be a non-negative int, got {n_players!r}")


def exact_shapley(
    n_players: int,
    value_fn: Callable[[frozenset[int]], float],
    max_players: int = 20,
) -> np.ndarray:
    """Compute exact Shapley values by enumerating all 2^n subsets.

    Evaluates `value_fn` exactly once per subset using a bitmask cache.

    Args:
        n_players: Number of players indexed 0 .. n_players - 1.
        value_fn: Coalition value function taking a frozenset of player indices.
        max_players: Safety limit on n_players (default 20).

    Returns:
        1D float64 array of shape (n_players,) with exact Shapley credits.
    """
    _validate_n_players(n_players)
    if isinstance(max_players, bool) or not isinstance(max_players, int) or max_players < 1:
        raise ValueError(f"max_players must be a positive int, got {max_players!r}")
    if n_players > max_players:
        raise ValueError(
            f"n_players={n_players} exceeds max_players={max_players}; "
            "exact enumeration is O(2^n) and is disallowed above this limit."
        )

    if n_players == 0:
        return np.zeros(0, dtype=np.float64)

    n_subsets = 1 << n_players
    values = np.empty(n_subsets, dtype=np.float64)
    for mask in range(n_subsets):
        coalition = frozenset(i for i in range(n_players) if (mask >> i) & 1)
        values[mask] = float(value_fn(coalition))

    weights = np.array(
        [1.0 / (n_players * math.comb(n_players - 1, k)) for k in range(n_players)],
        dtype=np.float64,
    )

    credits = np.zeros(n_players, dtype=np.float64)
    for i in range(n_players):
        bit = 1 << i
        total = 0.0
        for mask in range(n_subsets):
            if mask & bit:
                continue
            marginal = values[mask | bit] - values[mask]
            total += weights[mask.bit_count()] * marginal
        credits[i] = total

    return credits


def leave_one_out(
    n_players: int,
    value_fn: Callable[[frozenset[int]], float],
) -> np.ndarray:
    """Compute leave-one-out credit: v(N) - v(N \\ {i}) for each player i.

    Args:
        n_players: Number of players indexed 0 .. n_players - 1.
        value_fn: Coalition value function taking a frozenset of player indices.

    Returns:
        1D float64 array of shape (n_players,) with leave-one-out credits.
    """
    _validate_n_players(n_players)
    if n_players == 0:
        return np.zeros(0, dtype=np.float64)

    grand_coalition = frozenset(range(n_players))
    v_all = float(value_fn(grand_coalition))

    credits = np.empty(n_players, dtype=np.float64)
    for i in range(n_players):
        without_i = grand_coalition - {i}
        credits[i] = v_all - float(value_fn(without_i))
    return credits