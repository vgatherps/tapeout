"""Event-aware topological sort subsystem (IR-independent)."""

from tapeout.sort.engine import (
    CutConfig,
    SortError,
    topological_sort,
    topological_sort_with_scheduler,
    validate_graph,
)
from tapeout.sort.guards import EventChains, PlanGuards
from tapeout.sort.live_tracker import LiveVariableTracker
from tapeout.sort.reachability import ReachabilityIndex, forward_closure, restrict_to
from tapeout.sort.scheduler import (
    FifoScheduler,
    FscHeadroomPolicy,
    FscHeadroomScheduler,
    HeadroomConfig,
    Scheduler,
    SchedulerFactory,
    SortView,
)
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
    "CutConfig",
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
    "FifoScheduler",
    "FscHeadroomPolicy",
    "FscHeadroomScheduler",
    "HeadroomConfig",
    "LiveVariableTracker",
    "NodeId",
    "NodeItem",
    "NodeType",
    "PlanGuards",
    "PlanValidationError",
    "PlainNode",
    "ReachabilityIndex",
    "Scheduler",
    "SchedulerFactory",
    "SortError",
    "SortView",
    "forward_closure",
    "nodes_in_execution_order",
    "restrict_to",
    "topological_sort",
    "topological_sort_with_scheduler",
    "validate_graph",
    "validate_plan",
]
