"""
Module for handling pre-orders and partial orders.
"""

from __future__ import annotations

from itertools import combinations, permutations
from typing import Any, Iterator, List, Set, Tuple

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
        self._build_hasse_diagram()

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

    def _build_hasse_diagram(self):
        """Build the Hasse diagram for the pre-order."""
        # compute equivalence class by determining the component graph aka the condensation
        condensed = nx.condensation(self.graph)
        labeled_with_members = nx.relabel_nodes(
            condensed, lambda n: frozenset(condensed.nodes[n]["members"]), copy=False
        )
        # compute transitive reduction to get the Hasse diagram
        self.hasse_diagram = nx.transitive_reduction(labeled_with_members)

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


class PartialOrder(PreOrder):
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


def total_order_from_list(elements: List[Any]) -> PartialOrder:
    """
    Create a total order from a list (first element is smallest).
    """
    relations = set()
    for a, b in zip(elements[:-1], elements[1:], strict=True):
        relations.add((a, b))
    return PartialOrder.from_elements_and_relations(set(elements), relations)


def minimal_elements(poset: PreOrder) -> Set[Any]:
    """
    Find minimal elements in a pre-order/partial order.
    """
    minimals = set()
    for node in _source_nodes(poset.hasse_diagram):
        minimals.update(node)
    return minimals


def maximal_elements(poset: PreOrder) -> Set[Any]:
    """
    Find maximal elements in a pre-order/partial order.
    """
    maximals = set()
    for node in _terminal_nodes(poset.hasse_diagram):
        maximals.update(node)
    return maximals


def completions_of_poset(poset: PartialOrder) -> Iterator[PartialOrder]:
    """
    Generate all total order completions of the given partial order.
    Note: This can be computationally expensive for large posets.
    """
    # Generate all linear extensions via backtracking on minimal elements.
    # Build adjacency and indegree from the Hasse diagram (cover relations).
    node_to_elem = {}
    for node in poset.hasse_diagram.nodes():
        if isinstance(node, frozenset):
            if len(node) != 1:
                raise ValueError("PartialOrder has non-singleton node in Hasse diagram")
            elem = next(iter(node))
        else:
            elem = node
        node_to_elem[node] = elem

    adj = {node_to_elem[n]: set() for n in poset.hasse_diagram.nodes()}
    indeg = {node_to_elem[n]: 0 for n in poset.hasse_diagram.nodes()}
    for u, v in poset.hasse_diagram.edges():
        ue = node_to_elem[u]
        ve = node_to_elem[v]
        if ve not in adj[ue]:
            adj[ue].add(ve)
            indeg[ve] += 1

    def _backtrack(order: List[Any], available: Set[Any], current_indeg: dict) -> Iterator[PartialOrder]:
        if len(order) == len(adj):
            yield total_order_from_list(order)
            return
        for elem in list(available):
            new_available = set(available)
            new_available.remove(elem)
            new_indeg = dict(current_indeg)
            for succ in adj[elem]:
                new_indeg[succ] -= 1
                if new_indeg[succ] == 0:
                    new_available.add(succ)
            yield from _backtrack(order + [elem], new_available, new_indeg)

    initial_available = {e for e, d in indeg.items() if d == 0}
    yield from _backtrack([], initial_available, indeg)


def _source_nodes(diagram: nx.DiGraph) -> List[Any]:
    return [node for node, degree in diagram.in_degree() if degree == 0]


def _terminal_nodes(diagram: nx.DiGraph) -> List[Any]:
    return [node for node, degree in diagram.out_degree() if degree == 0]
