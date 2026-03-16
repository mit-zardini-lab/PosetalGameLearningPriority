from __future__ import annotations

from typing import Any, List, Set, Tuple

import networkx as nx


class PreOrder:
    """
    Represents a pre-order (reflexive and transitive relation).
    Stored as a dictionary of comparable pairs.
    """

    graph: nx.DiGraph  # The full graph of the pre-order (including all relations)
    hasse_diagram: nx.DiGraph  # One node per equivalence class, each equivalence class is a set of elements

    def __init__(self, graph: nx.DiGraph):
        self.graph = nx.transitive_closure(graph, reflexive=True)
        # We built the reflexive-transitive closure
        # thus, checking whether the relation is reflexive and transitive is unnecessary

        # Build the Hasse diagram for the pre-order
        # compute equivalence class by determining the component graph aka the condensation
        condensed = nx.condensation(self.graph)
        labeled_with_members = nx.relabel_nodes(
            condensed, lambda n: frozenset(condensed.nodes[n]["members"]), copy=False
        )
        # compute transitive reduction to get the Hasse diagram
        self.hasse_diagram = nx.transitive_reduction(labeled_with_members)

    @staticmethod
    def from_elements_and_relations(elements: Set[Any], relations: Set[Tuple[Any, Any]]) -> PreOrder:
        graph = nx.DiGraph()
        graph.add_nodes_from(elements)
        graph.add_edges_from(relations)
        return PreOrder(graph)

    @property
    def elements(self) -> Set[Any]:
        return set(self.graph.nodes)

    @property
    def relations(self) -> Set[Tuple[Any, Any]]:
        return set(self.graph.edges)

    def build_sub_preorder(self, subset: Set[Any]) -> PreOrder:
        """
        Build the sub-preorder induced on the given subset of elements.
        """
        assert subset.issubset(self.elements), "Subset must be within the elements of the preorder"
        return PreOrder(self.graph.subgraph(subset))

    def leq(self, a: Any, b: Any) -> bool:
        """Check if a <= b"""
        return (a, b) in self.graph.edges

    def less(self, a: Any, b: Any) -> bool:
        """Check if a < b (strict)"""
        return self.leq(a, b) and not self.leq(b, a)

    def geq(self, a: Any, b: Any) -> bool:
        """Check if a >= b"""
        return self.leq(b, a)

    def greater(self, a: Any, b: Any) -> bool:
        """Check if a > b (strict)"""
        return self.less(b, a)

    def minimal_elements(self) -> Set[Any]:
        """Return the set of minimal elements in the pre-order."""
        minimals = set()
        for node in _source_nodes(self.hasse_diagram):
            minimals.update(node)
        return minimals

    def maximal_elements(self) -> Set[Any]:
        """Return the set of maximal elements in the pre-order."""
        maximals = set()
        for node in _terminal_nodes(self.hasse_diagram):
            maximals.update(node)
        return maximals

    def __hash__(self):
        return hash(tuple([frozenset(self.elements), frozenset(self.relations)]))

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, PreOrder):
            return False
        return nx.is_isomorphic(self.graph, value.graph)

    def __repr__(self) -> str:
        # Use edges of the Hasse diagram for concise representation
        edges = list(self.hasse_diagram.edges())
        edges_to_show = []
        # if node has only one element, show that element instead of frozenset
        # if node has multiple elements, show as a set with curly braces
        for edge in edges:
            u, v = edge
            if len(u) == 1:
                u = next(iter(u))
            else:
                u = "{" + ", ".join(map(str, u)) + "}"
            if len(v) == 1:
                v = next(iter(v))
            else:
                v = "{" + ", ".join(map(str, v)) + "}"
            edges_to_show.append((u, v))
        return f"PreOrder(Elements: {self.elements}, Hasse edges: {edges_to_show})"


def _source_nodes(diagram: nx.DiGraph) -> List[Any]:
    return [node for node, degree in diagram.in_degree() if degree == 0]


def _terminal_nodes(diagram: nx.DiGraph) -> List[Any]:
    return [node for node, degree in diagram.out_degree() if degree == 0]
