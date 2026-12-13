"""Flat bag-of-scalars gather allocation planner."""

from tapeout.gather.graph_adapter import (
    HasNodes,
    extract_gather_inputs,
    plan_graph_gathers,
)
from tapeout.gather.plan import (
    CopySourceGroup,
    GatherAllocationPlan,
    GatherBuffer,
    GatherCopy,
    GatherPlanError,
    NestingInfo,
    plan_gather,
    validate_gather_plan,
)
from tapeout.ir.refs import Endpoint

__all__ = [
    "CopySourceGroup",
    "Endpoint",
    "GatherAllocationPlan",
    "GatherBuffer",
    "GatherCopy",
    "GatherPlanError",
    "HasNodes",
    "NestingInfo",
    "extract_gather_inputs",
    "plan_gather",
    "plan_graph_gathers",
    "validate_gather_plan",
]
