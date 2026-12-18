"""Coalition value wrapper bridging a DAG Executor to Shapley `value_fn`."""

from __future__ import annotations

from collections.abc import Sequence

from credit.dag import DAG
from credit.executor import Executor


class CoalitionValue:
    """Callable coalition value `v(S)` backed by an `Executor`."""

    def __init__(
        self,
        dag: DAG,
        executor: Executor,
        world_seeds: Sequence[int],
        cost_lambda: float = 0.0,
    ) -> None:
        """Bind a DAG, executor, evaluation seeds, and per-call cost coefficient."""
        raise NotImplementedError

    def __call__(self, coalition: frozenset[int]) -> float:
        """Return expected sink reward in [0, 1] minus per-call cost for coalition `S`."""
        raise NotImplementedError