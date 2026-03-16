from learning_priority import (
    Metric,
    PartialOrder,
    Player,
    PosetalGame,
    find_pure_nash_equilibria,
)


def main() -> None:
    payoff_matrix = [
        [0, 5, 5, 5],
        [-1, 2, 6, -2],
        [-1, 6, 2, -2],
        [-1, -3, -3, 6],
    ]
    metric_pos = Metric(
        name="pos",
        outcome_function=lambda ap: payoff_matrix[ap["A"]][ap["B"]],
    )
    metric_neg = Metric(
        name="neg",
        outcome_function=lambda ap: -payoff_matrix[ap["A"]][ap["B"]],
    )
    player1 = Player(
        player_id="A",
        actions={0, 1, 2, 3},
        metrics={metric_pos},
        preference=PartialOrder.from_elements_and_relations({"pos"}, {}),
    )
    player2 = Player(
        player_id="B",
        actions={0, 1, 2, 3},
        metrics={metric_neg},
        preference=PartialOrder.from_elements_and_relations({"neg"}, {}),
    )
    game = PosetalGame(players=[player1, player2])
    nes = find_pure_nash_equilibria(game)
    print(nes)


def main2() -> None:
    metric_values = {
        "A": [5, 5],
        "B": [5, 5],
    }
    metrics = {
        name: Metric(
            name=name,
            outcome_function=lambda ap, name=name: metric_values[name][ap["1"]],
        )
        for name in metric_values
    }
    player = Player(
        player_id="1",
        actions=set(range(len(metric_values["A"]))),
        metrics=set(metrics.values()),
        preference=PartialOrder.from_elements_and_relations(set(metric_values.keys()), set()),
    )
    game = PosetalGame(players=[player])
    nes = find_pure_nash_equilibria(game)
    print(nes)


if __name__ == "__main__":
    main2()
