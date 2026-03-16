import functools
import itertools
from abc import ABC, abstractmethod
from typing import Any, FrozenSet

import networkx as nx
from learning_priority.orders.protocols import SupportsPreOrder


class LazyPreOrder(ABC, SupportsPreOrder):
    _graph: nx.DiGraph
    _never_edges: set[tuple[Any, Any]]

    def __init__(self, elements: set) -> None:
        self._graph = nx.DiGraph()
        self._graph.add_nodes_from(elements)
        self._never_edges = set()

    @property
    def elements(self) -> set:
        return set(self._graph.nodes)

    def leq(self, a: Any, b: Any) -> bool:
        if (a, b) in self._never_edges:
            return False
        if self._graph.has_edge(a, b):
            return True

        # we haven't compared these elements before, so we need to check the induced pre-order
        if not self._graph.has_node(a):
            self._graph.add_node(a)
            self._graph.add_edge(a, a)  # add reflexive edge for a
        if not self._graph.has_node(b):
            self._graph.add_node(b)
            self._graph.add_edge(b, b)  # add reflexive edge for b
        if self._check_leq(a, b):
            self._add_edge_and_keep_transitive(a, b)
        else:
            self._never_edges.add((a, b))

        return self._graph.has_edge(a, b)

    def _add_edge_and_keep_transitive(self, a: Any, b: Any) -> None:
        self._graph.add_edge(a, b)
        # add transitive edges
        preds = list(self._graph.predecessors(a))
        succs = list(self._graph.successors(b))
        for pred, succ in itertools.product(preds, succs):
            self._graph.add_edge(pred, succ)
            # assert (pred, succ) not in self._never_edges
            # assert self._check_leq(pred, succ)

    def build_sub_preorder(self, subset: set) -> SupportsPreOrder:
        if not subset.issubset(self.elements):
            raise ValueError("Subset must be within the elements of the pre-order")
        return LazySubPreOrder(self, subset)

    @functools.cache
    def minimal_elements(self) -> FrozenSet[Any]:
        return _minimal_elements(self, self.elements)

    @functools.cache
    def maximal_elements(self) -> FrozenSet[Any]:
        return _maximal_elements(self, self.elements)

    @abstractmethod
    def _check_leq(self, ap1: Any, ap2: Any) -> bool:
        """
        Check if ap1 <= ap2.
        """
        pass


class LazySubPreOrder(SupportsPreOrder):
    parent: LazyPreOrder
    subset: set

    def __init__(self, parent: LazyPreOrder, subset: set) -> None:
        self.parent = parent
        self.subset = subset

    @property
    def elements(self) -> set:
        return set(self.subset)

    def leq(self, a: Any, b: Any) -> bool:
        return self.parent.leq(a, b)

    def build_sub_preorder(self, subset: set) -> SupportsPreOrder:
        if not subset.issubset(self.subset):
            raise ValueError("Subset must be within the elements of the pre-order")
        return LazySubPreOrder(self.parent, subset)

    def minimal_elements(self) -> FrozenSet[Any]:
        return _minimal_elements(self.parent, self.subset)

    def maximal_elements(self) -> FrozenSet[Any]:
        return _maximal_elements(self.parent, self.subset)


def _minimal_elements(order: LazyPreOrder, elements: set) -> FrozenSet[Any]:
    minimals = set()
    for e in elements:
        if any(order.less(m, e) for m in minimals):
            # e is dominated by one of the current minimals, so we can skip it
            continue
        minimals.difference_update([m for m in minimals if order.greater(m, e)])
        minimals.add(e)
    return frozenset(minimals)


def _maximal_elements(order: LazyPreOrder, elements: set) -> FrozenSet[Any]:
    maximals = set()
    for e in elements:
        if any(order.greater(m, e) for m in maximals):
            # e is dominated by one of the current maximals, so we can skip it
            continue
        maximals.difference_update([m for m in maximals if order.less(m, e)])
        maximals.add(e)
    return frozenset(maximals)
