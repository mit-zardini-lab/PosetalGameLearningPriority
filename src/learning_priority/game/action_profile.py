from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ActionProfile:
    """
    Represents an action profile (tuple of actions for all players).
    """

    action_profile: Dict[str, str]  # Mapping from player_id to action

    def __getitem__(self, player_id: str) -> str:
        return self.action_profile[player_id]

    def __iter__(self):
        return iter(self.action_profile.items())

    def __len__(self) -> int:
        return len(self.action_profile)

    def __hash__(self) -> int:
        return hash(frozenset(self.action_profile.items()))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ActionProfile):
            return NotImplemented
        return self.action_profile == other.action_profile
