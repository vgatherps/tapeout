"""Flat bag-of-scalars gather allocation planner."""

from tapeout.gather.graph_adapter import plan_gather_from_graph
from tapeout.gather.plan import (
    CopySourceGroup,
    Endpoint,
    GatherAllocationPlan,
    GatherBuffer,
    GatherCopy,
    GatherPlanError,
    NestingInfo,
    plan_gather,
    validate_gather_plan,
)

__all__ = [
    "CopySourceGroup",
    "Endpoint",
    "GatherAllocationPlan",
    "GatherBuffer",
    "GatherCopy",
    "GatherPlanError",
    "NestingInfo",
    "plan_gather",
    "plan_gather_from_graph",
    "validate_gather_plan",
]
