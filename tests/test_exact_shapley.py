"""Unit tests for exact Shapley values and leave-one-out credit."""

from __future__ import annotations

import numpy as np
import pytest

from credit.exact import exact_shapley, leave_one_out
from credit.seeding import seed_everything


def test_efficiency_random_additive_and_non_additive() -> None:
    rng = seed_everything(42)
    n_players = 5
    grand = frozenset(range(n_players))
    empty = frozenset()

    # Random additive game
    weights = rng.uniform(-2.0, 2.0, size=n_players)

    def additive_v(coalition: frozenset[int]) -> float:
        return float(sum(weights[i] for i in coalition))

    add_credits = exact_shapley(n_players, additive_v)
    np.testing.assert_allclose(
        add_credits.sum(),
        additive_v(grand) - additive_v(empty),
        atol=1e-9,
    )

    # Random non-additive game (including non-zero v(empty))
    table = {
        frozenset(i for i in range(n_players) if (mask >> i) & 1): float(
            rng.uniform(-1.0, 2.0)
        )
        for mask in range(1 << n_players)
    }

    def non_additive_v(coalition: frozenset[int]) -> float:
        return table[coalition]

    non_add_credits = exact_shapley(n_players, non_additive_v)
    np.testing.assert_allclose(
        non_add_credits.sum(),
        non_additive_v(grand) - non_additive_v(empty),
        atol=1e-9,
    )


def test_additive_game_recovers_weights() -> None:
    weights = np.array([1.5, -0.5, 2.0, 0.0], dtype=np.float64)

    def value_fn(coalition: frozenset[int]) -> float:
        return float(sum(weights[i] for i in coalition))

    credits = exact_shapley(len(weights), value_fn)
    np.testing.assert_allclose(credits, weights, atol=1e-9)


def test_symmetry_interchangeable_players() -> None:
    # Player 1 is required alongside at least one of {0, 2}; 0 and 2 are symmetric.
    def value_fn(coalition: frozenset[int]) -> float:
        return 1.0 if (1 in coalition and (0 in coalition or 2 in coalition)) else 0.0

    credits = exact_shapley(3, value_fn)
    np.testing.assert_allclose(credits[0], credits[2], atol=1e-9)
    np.testing.assert_allclose(credits, [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], atol=1e-9)


def test_dummy_player() -> None:
    def value_fn(coalition: frozenset[int]) -> float:
        return 1.0 if 0 in coalition else 0.0

    credits = exact_shapley(3, value_fn)
    np.testing.assert_allclose(credits, [1.0, 0.0, 0.0], atol=1e-9)


def test_two_identical_workers_one_suffices() -> None:
    def value_fn(coalition: frozenset[int]) -> float:
        return 1.0 if len(coalition) > 0 else 0.0

    shapley_credits = exact_shapley(2, value_fn)
    loo_credits = leave_one_out(2, value_fn)

    np.testing.assert_allclose(shapley_credits, [0.5, 0.5], atol=1e-9)
    np.testing.assert_allclose(loo_credits, [0.0, 0.0], atol=1e-9)


def test_two_identical_workers_with_call_cost() -> None:
    lam = 0.1

    def value_fn(coalition: frozenset[int]) -> float:
        reward = 1.0 if len(coalition) > 0 else 0.0
        return reward - lam * len(coalition)

    shapley_credits = exact_shapley(2, value_fn)
    loo_credits = leave_one_out(2, value_fn)

    np.testing.assert_allclose(shapley_credits, [0.4, 0.4], atol=1e-9)
    np.testing.assert_allclose(loo_credits, [-0.1, -0.1], atol=1e-9)


def test_and_pair_over_credit_in_loo() -> None:
    def value_fn(coalition: frozenset[int]) -> float:
        return 1.0 if (0 in coalition and 1 in coalition) else 0.0

    shapley_credits = exact_shapley(2, value_fn)
    loo_credits = leave_one_out(2, value_fn)

    np.testing.assert_allclose(shapley_credits, [0.5, 0.5], atol=1e-9)
    np.testing.assert_allclose(loo_credits, [1.0, 1.0], atol=1e-9)


def test_input_validation_and_player_limit() -> None:
    def zero_v(_: frozenset[int]) -> float:
        return 0.0

    with pytest.raises(ValueError):
        exact_shapley(21, zero_v)

    with pytest.raises(ValueError):
        exact_shapley(5, zero_v, max_players=4)

    with pytest.raises(ValueError):
        exact_shapley(-1, zero_v)

    with pytest.raises(ValueError):
        exact_shapley(True, zero_v)


def test_value_fn_called_once_per_subset() -> None:
    seen: list[frozenset[int]] = []

    def counting_v(coalition: frozenset[int]) -> float:
        seen.append(coalition)
        return float(len(coalition))

    exact_shapley(4, counting_v)
    assert len(seen) == 16
    assert len(set(seen)) == 16

    seen.clear()
    leave_one_out(4, counting_v)
    assert len(seen) == 5
    assert len(set(seen)) == 5