"""Event-aware topological sort subsystem (IR-independent)."""

from tapeout.sort.guards import EventChains, PlanGuards
from tapeout.sort.reachability import ReachabilityIndex, forward_closure, restrict_to
from tapeout.sort.types import (
    CutContinuation,
    EdgeId,
    EventHandler,
    EventId,
    ExecutionClass,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionHints,
    ExecutionItem,
    ExecutionPlan,
    NodeId,
    NodeItem,
    NodeType,
    PlainNode,
    nodes_in_execution_order,
)
from tapeout.sort.validation import PlanValidationError, validate_plan

__all__ = [
    "CutContinuation",
    "EdgeId",
    "EventChains",
    "EventHandler",
    "EventId",
    "ExecutionClass",
    "ExecutionFrame",
    "ExecutionGraph",
    "ExecutionHints",
    "ExecutionItem",
    "ExecutionPlan",
    "NodeId",
    "NodeItem",
    "NodeType",
    "PlanGuards",
    "PlanValidationError",
    "PlainNode",
    "ReachabilityIndex",
    "forward_closure",
    "nodes_in_execution_order",
    "restrict_to",
    "validate_plan",
]
