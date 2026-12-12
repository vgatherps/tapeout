"""Independent one-pass ExecutionPlan validation against its source ExecutionGraph."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from tapeout.sort.types import (
    EventHandler,
    EventId,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionItem,
    ExecutionPlan,
    NodeId,
    NodeItem,
)


class PlanValidationError(ValueError):
    """Raised when an `ExecutionPlan` violates a soundness rule for its graph."""


@dataclass(frozen=True, slots=True)
class _FrameInstance:
    """One frame instance encountered during the validation walk (index 0 is root)."""

    parent: int | None
    event: EventId | None


class _ValidationWalk:
    """Independent validation state.

    Maintains its own frame-instance stack and event-parent arithmetic rather than
    sharing `EventChains` from `guards.py`, keeping validation an independent check on
    the sort engine.
    """

    __slots__ = (
        "_graph",
        "_frames",
        "_open",
        "_open_events",
        "_open_event_set",
        "_placed",
        "_event_parents",
    )

    def __init__(self, graph: ExecutionGraph) -> None:
        self._graph = graph
        self._frames: list[_FrameInstance] = [_FrameInstance(parent=None, event=None)]
        self._open: list[int] = [0]
        self._open_events: list[EventId] = []
        self._open_event_set: set[EventId] = set()
        self._placed: dict[NodeId, int] = {}
        self._event_parents: dict[EventId, tuple[EventId | None, int]] = {}

    @property
    def placed(self) -> dict[NodeId, int]:
        return self._placed

    def walk_items(self, items: Sequence[ExecutionItem]) -> None:
        stack: list[tuple[Iterator[ExecutionItem], EventId | None]] = [(iter(items), None)]
        while stack:
            it, frame_event = stack[-1]
            item = next(it, None)
            if item is None:
                stack.pop()
                if frame_event is not None:
                    self._open.pop()
                    self._open_events.pop()
                    self._open_event_set.remove(frame_event)
                continue
            if isinstance(item, NodeItem):
                self._visit_call(item.node_id)
            elif isinstance(item, ExecutionFrame):
                self._open_frame(item.event_id)
                stack.append((iter(item.items), item.event_id))

    def _current(self) -> int:
        return self._open[-1]

    def _open_frame(self, event: EventId) -> None:
        current = self._current()
        if event in self._open_event_set:
            raise PlanValidationError(
                f"rule 2 (no event encloses itself): frame {event} opens inside "
                f"frames {self._open_events}"
            )

        if event in self._graph.external_events:
            if current != 0:
                raise PlanValidationError(
                    f"rule 2 (external frames open at root): frame of external event "
                    f"{event} opens inside frames {self._open_events}"
                )
            parent: EventId | None = None
        elif event in self._graph.events:
            producer = self._graph.events[event]
            producer_frame = self._placed.get(producer)
            if producer_frame is None:
                raise PlanValidationError(
                    f"rule 3 (frame after its producer): frame {event} opens before "
                    f"its producer {producer}"
                )
            # A frame opening at root or directly in its producer's frame instance has
            # only events that enclose the producer. Otherwise, events on the producer's
            # frame path are distinct (rule 2), so every open event is among them iff as
            # many of them are currently open.
            open_on_path = len(self._open_events)
            if current != 0 and current != producer_frame:
                open_on_path = 0
                frame_idx = producer_frame
                while True:
                    inst = self._frames[frame_idx]
                    if inst.parent is None or inst.event is None:
                        break
                    if inst.event in self._open_event_set:
                        open_on_path += 1
                    frame_idx = inst.parent
            if open_on_path != len(self._open_events):
                producer_context = self._context_of(producer_frame)
                raise PlanValidationError(
                    f"rule 3 (enclosing events also enclose the producer): frame {event} "
                    f"opens inside events {self._open_events}, but its producer {producer} "
                    f"ran inside events {producer_context}"
                )
            parent = self._frames[producer_frame].event
        else:
            raise PlanValidationError(
                f"rule 1 (known events): frame of event {event}, which the graph does not know"
            )

        if event not in self._event_parents:
            depth = self._depth(parent) + 1
            self._event_parents[event] = (parent, depth)

        self._frames.append(_FrameInstance(parent=current, event=event))
        self._open.append(len(self._frames) - 1)
        self._open_events.append(event)
        self._open_event_set.add(event)

    def _context_of(self, frame_idx: int) -> list[EventId]:
        context: set[EventId] = set()
        while True:
            inst = self._frames[frame_idx]
            if inst.parent is None:
                break
            if inst.event is not None:
                context.add(inst.event)
            frame_idx = inst.parent
        return sorted(context)

    def _depth(self, event: EventId | None) -> int:
        if event is None:
            return 0
        return self._event_parents[event][1]

    def _parent(self, event: EventId | None) -> EventId | None:
        assert event is not None
        return self._event_parents[event][0]

    def _closed_set(self, event: EventId | None) -> list[EventId]:
        closed: set[EventId] = set()
        curr = event
        while curr is not None:
            closed.add(curr)
            curr = self._parent(curr)
        return sorted(closed)

    def _visit_call(self, node_id: NodeId) -> None:
        deps = self._graph.nodes.get(node_id)
        if deps is None:
            raise PlanValidationError(
                f"rule 1 (known calls): call {node_id}, which the graph does not know"
            )
        node_type = self._graph.node_types.get(node_id)
        if node_type is None:
            raise PlanValidationError(
                f"rule 1 (known calls): call {node_id} has no node type"
            )
        if node_id in self._placed:
            raise PlanValidationError(
                f"rule 1 (every call exactly once): call {node_id} occurs twice"
            )
        for dep_id in deps:
            if dep_id not in self._placed:
                raise PlanValidationError(
                    f"rule 1 (dependencies first): call {node_id} occurs before its "
                    f"dependency {dep_id}"
                )

        if isinstance(node_type, EventHandler):
            if not self._open_events or self._open_events[-1] != node_type.event:
                raise PlanValidationError(
                    f"rule 4 (handler inside its event's frame): handler {node_id} of "
                    f"event {node_type.event} sits inside frames {self._open_events}"
                )
        else:
            shared = self._shared_innermost_event(deps)
            innermost = self._frames[self._current()].event
            if shared != innermost:
                raise PlanValidationError(
                    f"rule 5 (plain call runs under the events its dependencies share): "
                    f"call {node_id} sits inside frames {self._open_events} with closed "
                    f"event set {self._closed_set(innermost)}, but its dependencies share "
                    f"{self._closed_set(shared)}"
                )

        self._placed[node_id] = self._current()

    def _shared_innermost_event(self, deps: Sequence[NodeId]) -> EventId | None:
        if not deps:
            return None
        shared = self._frames[self._placed[deps[0]]].event
        for dep_id in deps[1:]:
            if shared is None:
                break
            other = self._frames[self._placed[dep_id]].event
            while self._depth(shared) > self._depth(other):
                shared = self._parent(shared)
            while self._depth(other) > self._depth(shared):
                other = self._parent(other)
            while shared != other:
                shared = self._parent(shared)
                other = self._parent(other)
        return shared


def validate_plan(plan: ExecutionPlan, graph: ExecutionGraph) -> None:
    """Validate that `plan` is a legal execution schedule of `graph`.

    Enforces all five soundness rules in a single execution-order walk:
    1. Plan metadata matches the graph; every call occurs once after its dependencies;
       no unknown calls/events or dual external+internal events.
    2. External frames open at root; no event frame encloses a frame of its own event.
    3. Internal frames open after their registered producer, and every enclosing event
       also encloses the producer.
    4. Event handlers sit directly inside a frame of their own event.
    5. Plain calls sit at a place whose closed event set equals the intersection of
       their dependencies' closed event sets (or root if dependency-free).
    """
    if dict(plan.node_types) != graph.node_types:
        raise PlanValidationError(
            "rule 1 (plan maps equal the graph's): node_types differ"
        )
    if dict(plan.events) != graph.events:
        raise PlanValidationError(
            "rule 1 (plan maps equal the graph's): events differ"
        )
    if plan.external_events != graph.external_events:
        raise PlanValidationError(
            "rule 1 (plan maps equal the graph's): external_events differ"
        )
    for event, producer in plan.events.items():
        if event in plan.external_events:
            raise PlanValidationError(
                f"rule 1 (known events): event {event} is registered both as external "
                f"and as produced by {producer}"
            )

    walk = _ValidationWalk(graph)
    walk.walk_items(plan.root)

    if len(walk.placed) != len(graph.nodes):
        missing = sorted(nid for nid in graph.nodes if nid not in walk.placed)
        raise PlanValidationError(
            f"rule 1 (every call exactly once): calls {missing} are missing from the plan"
        )
