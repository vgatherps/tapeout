"""Per-method AccessTable model for lowered graph preparation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from typing import NewType

from tapeout.ir.refs import Endpoint, OutputRef

CallId = NewType("CallId", int)


class CallKind(Enum):
    """Execution phase / role of a lowered node method call."""

    INIT = "init"
    COMPUTE = "compute"
    EVENT_HANDLER = "event_handler"
    CLEANUP = "cleanup"
    SYNTHETIC_EVENT_JOIN = "synthetic_event_join"
    SYNTHETIC_EXTERNAL_HANDLER = "synthetic_external_handler"
    SYNTHETIC_EVENT_HANDLER = "synthetic_event_handler"


RUNTIME_CALL_KINDS: frozenset[CallKind] = frozenset(
    {
        CallKind.COMPUTE,
        CallKind.EVENT_HANDLER,
        CallKind.SYNTHETIC_EVENT_JOIN,
        CallKind.SYNTHETIC_EXTERNAL_HANDLER,
        CallKind.SYNTHETIC_EVENT_HANDLER,
    }
)

_SYNTHETIC_CALL_KINDS: frozenset[CallKind] = frozenset(
    {
        CallKind.SYNTHETIC_EVENT_JOIN,
        CallKind.SYNTHETIC_EXTERNAL_HANDLER,
        CallKind.SYNTHETIC_EVENT_HANDLER,
    }
)


@dataclass(frozen=True, slots=True)
class MethodAccess:
    """Per-method scheduling dependency, write, and event footprint for a single lowered call.

    ``upstream_reads`` is the deduplicated set of upstream ``Endpoint`` scheduling
    dependencies obtained by flattening through transparent views and gathers — NOT
    necessarily the raw storage buffer read by the method. For example,
    ``VecSum(gather(x, x))`` reports ``upstream_reads == (ExternalRef("x"),)`` while
    downstream gather/copy planning resolves against the compacted IR input links
    before flattening so slot 1 still receives its copy.
    """

    call_id: CallId
    graph_node_id: int | None
    kind: CallKind
    method_name: str
    event_port: str | None
    upstream_reads: tuple[Endpoint, ...]
    writes: tuple[OutputRef, ...]
    event_writes: tuple[OutputRef, ...]
    trigger_event: Endpoint | None
    external_name: str | None = None


class AccessTable:
    """Immutable dense table of lowered ``MethodAccess`` records indexed by ``CallId``."""

    __slots__ = (
        "_calls",
        "_calls_by_node",
        "_writers_by_ref",
        "_event_writers_by_ref",
        "_runtime_calls",
    )

    def __init__(self, calls: tuple[MethodAccess, ...]) -> None:
        calls_by_node: dict[int, list[MethodAccess]] = {}
        writers_by_ref: dict[OutputRef, list[CallId]] = {}
        event_writers_by_ref: dict[OutputRef, list[CallId]] = {}
        runtime_calls: list[MethodAccess] = []

        for idx, entry in enumerate(calls):
            if entry.call_id != idx:
                raise ValueError(
                    f"AccessTable calls must have dense CallIds 0..N-1; "
                    f"index {idx} has call_id={entry.call_id}"
                )
            if entry.graph_node_id is not None:
                calls_by_node.setdefault(entry.graph_node_id, []).append(entry)
            if entry.kind in RUNTIME_CALL_KINDS:
                runtime_calls.append(entry)
            if entry.kind not in _SYNTHETIC_CALL_KINDS:
                for wref in entry.writes:
                    writers_by_ref.setdefault(wref, []).append(entry.call_id)
                for ev_ref in entry.event_writes:
                    event_writers_by_ref.setdefault(ev_ref, []).append(entry.call_id)

        self._calls: tuple[MethodAccess, ...] = calls
        self._calls_by_node: dict[int, tuple[MethodAccess, ...]] = {
            nid: tuple(entries) for nid, entries in calls_by_node.items()
        }
        self._writers_by_ref: dict[OutputRef, tuple[CallId, ...]] = {
            ref: tuple(cids) for ref, cids in writers_by_ref.items()
        }
        self._event_writers_by_ref: dict[OutputRef, tuple[CallId, ...]] = {
            ref: tuple(cids) for ref, cids in event_writers_by_ref.items()
        }
        self._runtime_calls: tuple[MethodAccess, ...] = tuple(runtime_calls)

    @property
    def calls(self) -> tuple[MethodAccess, ...]:
        return self._calls

    def __len__(self) -> int:
        return len(self._calls)

    def __getitem__(self, call_id: CallId) -> MethodAccess:
        return self._calls[call_id]

    def __iter__(self) -> Iterator[MethodAccess]:
        return iter(self._calls)

    def calls_for_node(self, graph_node_id: int) -> tuple[MethodAccess, ...]:
        """Return all calls associated with ``graph_node_id`` in ``CallId`` order."""
        return self._calls_by_node.get(graph_node_id, ())

    def writers_of(self, output_ref: OutputRef) -> tuple[CallId, ...]:
        """Return all method call IDs that write ``output_ref`` (excluding synthetic calls)."""
        return self._writers_by_ref.get(output_ref, ())

    def event_writers_of(self, event_ref: OutputRef) -> tuple[CallId, ...]:
        """Return all method call IDs that fire ``event_ref`` (excluding synthetic calls)."""
        return self._event_writers_by_ref.get(event_ref, ())

    def runtime_calls(self) -> tuple[MethodAccess, ...]:
        """Return all schedulable runtime calls (including synthetic handlers and joins)."""
        return self._runtime_calls

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AccessTable):
            return NotImplemented
        return self._calls == other._calls

    def __repr__(self) -> str:
        return f"AccessTable(calls={self._calls!r})"
