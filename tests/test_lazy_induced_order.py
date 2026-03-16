import pytest
from learning_priority import ActionProfile, Metric
from learning_priority.orders import PartialOrder
from learning_priority.orders.lazy_induced_pre_order import LazyInducedPreOrder


@pytest.fixture
def player_id() -> str:
    return "1"


@pytest.fixture
def lazy_induced_order(player_id: str) -> LazyInducedPreOrder:
    metrics = frozenset(
        (
            Metric("A", lambda ap: min(int(ap[player_id]), 3)),
            Metric("B", lambda ap: -min(int(ap[player_id]), 4)),
            Metric("C", lambda ap: min(int(ap[player_id]), 4)),
            Metric("D", lambda ap: int(ap[player_id])),
        )
    )
    preference = PartialOrder.from_elements_and_relations(
        set(m.name for m in metrics), {("D", "C"), ("D", "B"), ("C", "A"), ("B", "A")}
    )
    action_space = {ActionProfile({player_id: str(i)}) for i in range(7)}

    return LazyInducedPreOrder(action_space, metrics, preference)


def test_lazy_induced_order_ordering(player_id: str, lazy_induced_order: LazyInducedPreOrder) -> None:
    aps = [ActionProfile({player_id: str(i)}) for i in range(10)]
    assert lazy_induced_order.less(aps[0], aps[1])
    assert lazy_induced_order.less(aps[1], aps[2])
    assert lazy_induced_order.less(aps[2], aps[3])
    assert not lazy_induced_order.leq(aps[3], aps[4]) and not lazy_induced_order.leq(aps[4], aps[3])
    assert lazy_induced_order.less(aps[4], aps[5])
    assert lazy_induced_order.less(aps[5], aps[6])


def test_lazy_induced_order_maximal(player_id: str, lazy_induced_order: LazyInducedPreOrder) -> None:
    assert lazy_induced_order.maximal_elements() == {ActionProfile({player_id: "6"}), ActionProfile({player_id: "3"})}


def test_lazy_induced_order_minimal(player_id: str, lazy_induced_order: LazyInducedPreOrder) -> None:
    assert lazy_induced_order.minimal_elements() == {ActionProfile({player_id: "0"})}
