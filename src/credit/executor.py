"""DAG execution and node-level caching interfaces."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from credit.dag import DAG


@dataclass(frozen=True)
class NodeCacheKey:
    """Cache key identifying a deterministic node execution."""

    node_id: str
    input_hash: str
    world_seed: int

    def digest(self) -> str:
        """Return a deterministic string hash for (node_id, input_hash, world_seed)."""
        raise NotImplementedError


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of running a coalition on a DAG for one world seed."""

    sink_reward: float
    node_outputs: Mapping[str, str]
    uncached_calls: int


class NodeCache(Protocol):
    """Protocol for node-level output caching."""

    def get(self, key: str) -> str | None:
        """Retrieve a cached node output by key digest, or None on miss."""
        ...

    def put(self, key: str, output: str) -> None:
        """Store a node output under its key digest."""
        ...


class Executor(Protocol):
    """Interface for executing a subset of DAG nodes with node-level caching."""

    cache: NodeCache

    def execute(
        self,
        dag: DAG,
        active_nodes: frozenset[str],
        world_seed: int,
    ) -> ExecutionResult:
        """Execute only `active_nodes` on `dag` under `world_seed` and return reward + outputs."""
        ...