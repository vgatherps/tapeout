"""Guards: the closed event sets under which calls execute in a plan."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence

from tapeout.sort.types import (
    EventId,
    ExecutionFrame,
    ExecutionItem,
    NodeId,
    NodeItem,
)


class EventChains:
    """Parent-linked event implication chains with lowest-common-ancestor lookup.

    For each event whose producer's place is known, stores the event it implies directly
    (`None` for an external event or one produced at root) and its depth in its chain.
    """

    __slots__ = ("_parents",)

    def __init__(self) -> None:
        self._parents: dict[EventId, tuple[EventId | None, int]] = {}

    def insert(self, event: EventId, parent: EventId | None) -> None:
        """Record that `event` implies `parent`, unless `event` is already known."""
        if event in self._parents:
            return
        depth = self.depth(parent) + 1
        self._parents[event] = (parent, depth)

    def contains(self, event: EventId) -> bool:
        """Return whether `event` has been recorded."""
        return event in self._parents

    def depth(self, event: EventId | None) -> int:
        """Return chain depth (`0` for root / `None`)."""
        if event is None:
            return 0
        return self._parents[event][1]

    def parent(self, event: EventId | None) -> EventId | None:
        """Return the direct parent event of `event`."""
        if event is None:
            raise ValueError("root has no parent")
        return self._parents[event][0]

    def events(self) -> Iterable[EventId]:
        """Return all recorded events."""
        return self._parents.keys()

    def deepest_common(self, guards: Iterable[EventId | None]) -> EventId | None:
        """Return the deepest event common to all chains in `guards` (`None` if none)."""
        iterator = iter(guards)
        try:
            shared = next(iterator)
        except StopIteration:
            return None

        for other in iterator:
            if shared is None:
                break
            while self.depth(shared) > self.depth(other):
                shared = self.parent(shared)
            while self.depth(other) > self.depth(shared):
                other = self.parent(other)
            while shared != other:
                shared = self.parent(shared)
                other = self.parent(other)

        return shared


class PlanGuards:
    """Guard analysis for every call in a plan, derived from the plan and producers.

    An event's parent is the deepest event shared by the guards of its producers (one for
    a sorted plan, or several when a caller retains all writers of an event). A producer
    absent from the plan, or an event with no producers, counts as produced at root.
    """

    __slots__ = ("_calls", "_chains")

    def __init__(
        self,
        calls: dict[NodeId, EventId | None],
        chains: EventChains,
    ) -> None:
        self._calls = calls
        self._chains = chains

    @classmethod
    def from_plan(
        cls,
        root: Sequence[ExecutionItem],
        producers: Callable[[EventId], Sequence[NodeId]],
    ) -> PlanGuards:
        """Walk `root` in execution order, computing each call's innermost guard."""
        calls: dict[NodeId, EventId | None] = {}
        chains = EventChains()

        stack: list[tuple[Iterator[ExecutionItem], EventId | None]] = [(iter(root), None)]
        while stack:
            it, current = stack[-1]
            item = next(it, None)
            if item is None:
                stack.pop()
                continue
            if isinstance(item, NodeItem):
                calls[item.node_id] = current
            elif isinstance(item, ExecutionFrame):
                event = item.event_id
                if not chains.contains(event):
                    parent = chains.deepest_common(
                        calls.get(producer) for producer in producers(event)
                    )
                    chains.insert(event, parent)
                stack.append((iter(item.items), event))

        return cls(calls=calls, chains=chains)

    def shared(self, calls: Iterable[NodeId]) -> EventId | None:
        """Return the innermost event shared by `calls` (`None` for root).

        A call not present in the plan counts as sitting at root.
        """
        return self._chains.deepest_common(self._calls.get(call) for call in calls)

    def implied_by(self, fired: Callable[[EventId], bool]) -> list[EventId]:
        """Return all events implied by fired events in ascending `EventId` order."""
        implied: set[EventId] = set()
        for event in self._chains.events():
            if not fired(event):
                continue
            parent = self._chains.parent(event)
            while parent is not None:
                if parent in implied:
                    break
                implied.add(parent)
                parent = self._chains.parent(parent)
        return sorted(implied)
