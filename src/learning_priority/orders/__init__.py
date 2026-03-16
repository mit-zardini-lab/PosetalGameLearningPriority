"""
Module for handling pre-orders and partial orders.
"""

from __future__ import annotations

from typing import Any, Iterator, List, Set

from learning_priority.orders.partial_order import PartialOrder
from learning_priority.orders.pre_order import PreOrder


def total_order_from_list(elements: List[Any]) -> PartialOrder:
    """
    Create a total order from a list (first element is smallest).
    """
    relations = set(zip(elements[:-1], elements[1:], strict=True))
    return PartialOrder.from_elements_and_relations(set(elements), relations)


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
