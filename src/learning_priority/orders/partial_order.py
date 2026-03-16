from __future__ import annotations

from typing import Any, Set, Tuple

import networkx as nx
from learning_priority.orders.pre_order import PreOrder
from learning_priority.orders.protocols import SupportsPartialOrder


class PartialOrder(PreOrder, SupportsPartialOrder):
    """
    Represents a partial order (reflexive, transitive, antisymmetric).
    """

    def __init__(self, graph: nx.DiGraph) -> None:
        super().__init__(graph)

        # Check antisymmetry
        for a, b in self.graph.edges:
            if a != b and (b, a) in self.graph.edges:
                raise ValueError(f"Partial order not antisymmetric: both ({a}, {b}) and ({b}, {a}) for a != b")

    @staticmethod
    def from_elements_and_relations(elements: Set[Any], relations: Set[Tuple[Any, Any]]) -> PartialOrder:
        graph = nx.DiGraph()
        graph.add_nodes_from(elements)
        graph.add_edges_from(relations)
        return PartialOrder(graph)

    def __repr__(self) -> str:
        edges = list(self.hasse_diagram.edges())
        # Here every node is a singleton set since it's a partial order
        edges_to_show = []
        for edge in edges:
            u, v = edge
            u = next(iter(u))  # singleton
            v = next(iter(v))  # singleton
            edges_to_show.append((u, v))
        return f"PartialOrder(Elements: {self.elements}, Hasse edges: {edges_to_show})"
