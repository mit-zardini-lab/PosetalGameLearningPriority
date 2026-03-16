from typing import Dict, FrozenSet

import networkx as nx
from learning_priority.game.action_profile import ActionProfile
from learning_priority.game.metric import Metric
from learning_priority.orders import PartialOrder
from learning_priority.orders.lazy_pre_order import LazyPreOrder


class LazyInducedPreOrder(LazyPreOrder):
    _metrics: Dict[str, Metric]
    _preference: PartialOrder

    def __init__(self, action_space: set[ActionProfile], metrics: FrozenSet[Metric], preference: PartialOrder) -> None:
        super().__init__(action_space)
        self._metrics = {m.name: m for m in metrics}
        self._preference = preference

    def _check_leq(self, ap1: ActionProfile, ap2: ActionProfile) -> bool:
        """
        Check if ap1 <= ap2 according to the induced pre-order defined by the metrics and preference.

         Basic idea of the algorithm:
         When looking at all reverse paths in the Hasse diagram of the preference,
         we must not see a metric where ap1 is strictly greater than ap2,
         before we see a metric where ap2 is strictly greater than ap1.
        """
        hasse = self._preference.hasse_diagram

        dominated = set()
        topo_nodes = list(reversed(list(nx.topological_sort(hasse))))

        for node in topo_nodes:
            if node in dominated:
                continue

            assert len(node) == 1
            metric_name = next(iter(node))
            val1 = self._metrics[metric_name].evaluate(ap1)
            val2 = self._metrics[metric_name].evaluate(ap2)

            if val1 < val2:
                # ap2 is strictly greater than ap1
                # all nodes reachable from this node are dominated, so we do not need to check them anymore
                dominated.update(nx.ancestors(hasse, node))
            elif val1 > val2:
                # ap1 is strictly greater than ap2
                # since we go in reverse topological order, this node cannot be dominated
                # thus, we have found a counterexample and can stop
                return False
            else:
                # ap1 and ap2 are equal on this metric
                # we need to keep checking the predecessors
                pass
        return True
