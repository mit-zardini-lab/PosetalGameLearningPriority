from typing import FrozenSet

from learning_priority import PartialOrder
from learning_priority.game.metric import Metric


class Player:
    """
    Represents a player in a posetal game.
    """
    player_id: str
    actions: FrozenSet[str]
    metrics: FrozenSet[Metric]
    preference: PartialOrder  # Partial order over metric names

    def __init__(self,
                 player_id: str,
                 actions,
                 metrics,
                 preference: PartialOrder):
        """
        Initialize a player.

        Args:
            player_id: Unique identifier for the player
            actions: Set of available actions
            metrics: Set of metrics the player cares about
            preference: Partial order over the metrics (priority)
        """
        self.player_id = player_id
        self.actions = frozenset(actions) if not isinstance(actions, frozenset) else actions
        self.metrics = frozenset(metrics) if not isinstance(metrics, frozenset) else metrics

        # Validate that preference is over the metric names
        metric_names = {m.name for m in self.metrics}
        if set(preference.elements) != metric_names:
            raise ValueError("Preference must be defined over metric names")

        self.preference = preference
