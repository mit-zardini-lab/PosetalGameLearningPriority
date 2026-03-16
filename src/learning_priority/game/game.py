import copy
import functools
from itertools import product
from typing import Dict, List, Set

import networkx as nx
from learning_priority.game.action_profile import ActionProfile
from learning_priority.game.player import Player
from learning_priority.orders import PartialOrder, PreOrder
from learning_priority.orders.lazy_induced_pre_order import LazyInducedPreOrder
from learning_priority.orders.protocols import SupportsPreOrder


class PosetalGame:
    """
    Represents a posetal game with multiple players.
    """

    player_ids: List[str]
    players: List[Player]
    player_dict: Dict[str, Player]

    action_profiles: List[ActionProfile]
    induced_pre_order_for_players: Dict[str, SupportsPreOrder]  # induced pre-order for each player over action profiles

    def __init__(self, players: List[Player]):
        """
        Initialize a posetal game.

        Args:
            players: List of players in the game
        """
        self.players = players
        self.player_ids = [p.player_id for p in players]
        self.player_dict = {p.player_id: p for p in players}

        # Compute all possible action profiles
        self.action_profiles = []
        for actions_tuple in product(*[p.actions for p in players]):
            action_profile = {p.player_id: action for p, action in zip(players, actions_tuple)}
            self.action_profiles.append(ActionProfile(action_profile))

        self.induced_pre_order_for_players = {}
        for player in players:
            self.induced_pre_order_for_players[player.player_id] = self.induced_preorder_action_profiles(
                player.player_id
            )

    def get_player_by_id(self, player_id: str) -> Player:
        """Get a player by ID."""
        return self.player_dict[player_id]

    def evaluate_metrics(self, player_id: str, action_profile: ActionProfile) -> Dict[str, float]:
        """
        Evaluate all metrics for a player at a given action profile.

        Returns:
            Dictionary mapping metric names to their values
        """
        player = self.get_player_by_id(player_id)
        return {metric.name: metric.evaluate(action_profile) for metric in player.metrics}

    def induced_preorder_action_profiles(self, player_id: str) -> SupportsPreOrder:
        """
        Compute the induced pre-order over action profiles for a player.

        Based on Definition 2 in the write-up.
        """
        player = self.get_player_by_id(player_id)

        # Create element names from action profiles
        elements = set(self.action_profiles)

        return LazyInducedPreOrder(elements, player.metrics, player.preference)

    @functools.cache
    def induced_preorder_actions_of_player(
        self, player_id: str, other_players_actions: ActionProfile
    ) -> SupportsPreOrder:
        """
        Compute the induced pre-order over the actions of a player given fixed actions of other players.

        Args:
            player_id: ID of the player whose actions are being ordered
            other_players_actions: ActionProfile specifying actions of other players. Allowed to have this player's action missing or arbitrary.
        Returns:
            PreOrder over the ActionProfile, allowing only the specified player's actions to vary.
        """
        all_otherplayer_ids = [pid for pid in self.player_ids if pid != player_id]
        all_allowed_action_profiles = set([])

        action_dict_of_other_players = {pid: other_players_actions[pid] for pid in all_otherplayer_ids}
        for action in self.get_player_by_id(player_id).actions:
            this_action_profile_dict = copy.deepcopy(action_dict_of_other_players)
            this_action_profile_dict[player_id] = action
            all_allowed_action_profiles.add(ActionProfile(this_action_profile_dict))

        return self.induced_pre_order_for_players[player_id].build_sub_preorder(all_allowed_action_profiles)


def game_from_preference_dict(base_game: PosetalGame, preference_dict: Dict[str, PartialOrder]) -> PosetalGame:
    """
    Create a new PosetalGame from a base game and a dictionary of preferences for each player.

    Args:
        base_game: The original PosetalGame
        preference_dict: Dictionary mapping player IDs to their new PartialOrder preferences
    Returns:
        A new PosetalGame with updated player preferences
    """
    new_players = []
    for player in base_game.players:
        if player.player_id not in preference_dict:
            print(f"Warning: Player {player.player_id} not in preference_dict; using original preference.")
            new_players.append(player)
        else:
            new_pref = preference_dict[player.player_id]
            new_player = Player(
                player_id=player.player_id,
                actions=player.actions,
                metrics=player.metrics,
                preference=new_pref,
            )
            new_players.append(new_player)
    return PosetalGame(new_players)


def best_response(player: Player, other_players_actions: ActionProfile, game: PosetalGame) -> Set[str]:
    """
    Compute the best response actions for a player given other players' actions.

    Args:
        player: The player for whom to compute best responses
        other_players_actions: ActionProfile specifying actions of other players
        game: The PosetalGame instance
    Returns:
        Set of best response actions for the player
    """
    induced_preorder_over_action_profiles = game.induced_preorder_actions_of_player(
        player.player_id, other_players_actions
    )
    # Find maximal elements in the induced pre-order
    maximal_aps = induced_preorder_over_action_profiles.maximal_elements()
    # Extract the actions of the player from the maximal action profiles
    best_responses = set()
    for ap in maximal_aps:
        best_responses.add(ap[player.player_id])
    return best_responses
