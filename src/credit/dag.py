"""Task DAG data structures and topology interface."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class DAGNode:
    """Single worker delegation node in an orchestration DAG."""

    node_id: str
    role: str
    model: str
    subtask: str


class DAG:
    """Directed acyclic graph where edges define context visibility between nodes."""

    def __init__(
        self,
        nodes: Mapping[str, DAGNode],
        edges: Sequence[tuple[str, str]],
    ) -> None:
        """Initialize a task DAG with node definitions and directed visibility edges."""
        raise NotImplementedError

    def topological_order(self) -> list[str]:
        """Return node IDs in a valid topological execution order."""
        raise NotImplementedError

    def ancestors(self, node_id: str) -> frozenset[str]:
        """Return all strict ancestor node IDs of `node_id`."""
        raise NotImplementedError