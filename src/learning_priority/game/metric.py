from typing import Callable

from learning_priority.game.action_profile import ActionProfile


class Metric:
    """
    Represents a metric (outcome/reward function) for a player.

    A metric maps action profiles to real-valued outcomes.
    """

    name: str
    outcome_function: Callable[[ActionProfile], float]

    def __init__(self, name: str, outcome_function: Callable[[ActionProfile], float]):
        """
        Initialize a metric.

        Args:
            name: Name/identifier for this metric
            outcome_function: Function that takes an action profile and returns a real value
        """
        self.name = name
        self.outcome_function = outcome_function

    def evaluate(self, action_profile: ActionProfile) -> float:
        """Evaluate the metric for a given action profile."""
        return self.outcome_function(action_profile)
