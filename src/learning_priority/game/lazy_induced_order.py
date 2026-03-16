import itertools
from typing import Dict, FrozenSet

import networkx as nx
from learning_priority.game.action_profile import ActionProfile
from learning_priority.game.metric import Metric
from learning_priority.orders import PartialOrder


class LazyInducedPreOrder:
    _metrics: Dict[str, Metric]
    _preference: PartialOrder

    _graph: nx.DiGraph
    _never_edges: set[tuple[ActionProfile, ActionProfile]]

    def __init__(self, metrics: FrozenSet[Metric], preference: PartialOrder) -> None:
        self._metrics = {m.name: m for m in metrics}
        self._preference = preference

        self._graph = nx.DiGraph()
        self._never_edges = set()

    def leq(self, ap1: ActionProfile, ap2: ActionProfile) -> bool:
        if (ap1, ap2) in self._never_edges:
            return False
        if self._graph.has_edge(ap1, ap2):
            return True

        # we haven't compared these action profiles before, so we need to check the induced pre-order
        if not self._graph.has_node(ap1):
            self._graph.add_node(ap1)
            self._graph.add_edge(ap1, ap1)  # add reflexive edge for ap1
        if not self._graph.has_node(ap2):
            self._graph.add_node(ap2)
            self._graph.add_edge(ap2, ap2)  # add reflexive edge for ap2
        if self._check_induced_leq(ap1, ap2):
            self._add_edge_and_keep_transitive(ap1, ap2)
        else:
            self._never_edges.add((ap1, ap2))

        return self._graph.has_edge(ap1, ap2)

    def less(self, ap1: ActionProfile, ap2: ActionProfile) -> bool:
        return self.leq(ap1, ap2) and not self.leq(ap2, ap1)

    def geq(self, ap1: ActionProfile, ap2: ActionProfile) -> bool:
        return self.leq(ap2, ap1)

    def greater(self, ap1: ActionProfile, ap2: ActionProfile) -> bool:
        return self.less(ap2, ap1)

    def _add_edge_and_keep_transitive(self, ap1: ActionProfile, ap2: ActionProfile) -> None:
        self._graph.add_edge(ap1, ap2)
        # add transitive edges
        preds = list(self._graph.predecessors(ap1))
        succs = list(self._graph.successors(ap2))
        for pred, succ in itertools.product(preds, succs):
            self._graph.add_edge(pred, succ)
            # assert (pred, succ) not in self._never_edges
            # assert self._check_induced_leq(pred, succ)

    def _check_induced_leq(self, ap1: ActionProfile, ap2: ActionProfile) -> bool:
        """
        Check if ap1 <= ap2 according to the induced pre-order defined by the metrics and preference.

         Basic idea of the algorithm:
         When looking at all reverse paths in the Hasse diagram of the preference,
         we must not see a metric where ap1 is strictly greater than ap2,
         before we see a metric where ap2 is strictly greater than ap1.
        """
        hasse = self._preference.hasse_diagram

        closed_nodes = {}
        open_nodes = {n for n in hasse.nodes if hasse.out_degree(n) == 0}

        while open_nodes:
            node = open_nodes.pop()
            assert len(node) == 1
            metric_name = next(iter(node))
            val1 = self._metrics[metric_name].evaluate(ap1)
            val2 = self._metrics[metric_name].evaluate(ap2)
            if val1 < val2:
                # ap2 is strictly greater than ap1, so we complete the path and don't need to check further
                closed_nodes[node] = -1
            elif val1 > val2:
                # ap1 is strictly greater than ap2, so we have found a counterexample and can stop
                closed_nodes[node] = 1
                return False
            else:
                # ap1 and ap2 are equal on this metric, so we need to keep checking the predecessors
                closed_nodes[node] = 0
                # add all unclosed predecessors to open
                open_nodes.update(pred for pred in hasse.predecessors(node) if pred not in closed_nodes)
        return True
