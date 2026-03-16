from __future__ import annotations

from abc import abstractmethod, abstractproperty
from typing import Any, FrozenSet, Protocol


class SupportsPreOrder(Protocol):
    """
    A pre-order is a binary relation that is reflexive and transitive.
    """

    @property
    @abstractmethod
    def elements(self) -> set:
        """
        Returns the set of elements in the pre-order.
        """
        pass

    @abstractmethod
    def leq(self, a: Any, b: Any) -> bool:
        """
        Returns True if a <= b, False otherwise.
        """
        pass

    def less(self, a: Any, b: Any) -> bool:
        """
        Returns True if a < b (strict), False otherwise.
        """
        return self.leq(a, b) and not self.leq(b, a)

    def geq(self, a: Any, b: Any) -> bool:
        """
        Returns True if a >= b, False otherwise.
        """
        return self.leq(b, a)

    def greater(self, a: Any, b: Any) -> bool:
        """
        Returns True if a > b (strict), False otherwise.
        """
        return self.less(b, a)

    @abstractmethod
    def build_sub_preorder(self, subset: set) -> SupportsPreOrder:
        """
        Builds the sub-preorder induced on the given subset of elements.
        """
        pass

    @abstractmethod
    def minimal_elements(self) -> FrozenSet[Any]:
        """
        Returns the set of minimal elements in the pre-order.
        """
        pass

    @abstractmethod
    def maximal_elements(self) -> FrozenSet[Any]:
        """
        Returns the set of maximal elements in the pre-order.
        """
        pass


class SupportsPartialOrder(SupportsPreOrder, Protocol):
    """
    A partial order is a pre-order that is also antisymmetric.
    """

    pass
