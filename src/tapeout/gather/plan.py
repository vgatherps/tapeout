"""Flat bag-of-scalars gather allocation planner and independent verifier.

Under Tapeout's typed ``struct Board`` model, every ``TensorGather`` source is a
scalar and gather buffers never nest in one another. Locations are typed element
indices (zero byte-offset or ``TypeRegistry`` metadata): slot ``p`` of buffer ``B``
holds canonical source ``e`` in-place iff ``e`` is movable, ``B`` is ``e``'s winner
buffer (most distinct uncontested movable sources; ties to lowest ``buffer_id``),
and ``p`` is ``e``'s first occurrence in ``B``. All other slots receive single-hop copies.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from itertools import pairwise
from types import MappingProxyType

from tapeout.ir.refs import Endpoint, Link, data_of
from tapeout.registry.structural import ValueType, coerce_value_type_input

_EMPTY_NESTING: Mapping[Endpoint, NestingInfo] = MappingProxyType({})


class GatherPlanError(ValueError):
    """Raised when gather planner inputs or an allocation plan are invalid."""


def _require_int_coord(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GatherPlanError(f"{label} must be an int, got {value!r}")
    return value


@dataclass(frozen=True, slots=True, init=False)
class GatherBuffer:
    """One dense gather destination buffer and its ordered scalar sources."""

    buffer_id: int
    sources: tuple[Link, ...]
    element_type: ValueType

    def __init__(
        self,
        buffer_id: int,
        sources: tuple[Link, ...],
        element_type: ValueType | str,
    ) -> None:
        buf_id = _require_int_coord(buffer_id, "buffer_id")
        if buf_id < 0:
            raise GatherPlanError(f"buffer_id must be a non-negative int, got {buffer_id!r}")
        if not sources:
            raise GatherPlanError(f"GatherBuffer {buffer_id} must have at least one source")
        if isinstance(element_type, str) and not element_type:
            raise GatherPlanError(f"GatherBuffer {buffer_id} element_type must be non-empty")
        try:
            vt = coerce_value_type_input(
                element_type, context=f"GatherBuffer {buffer_id} element_type"
            )
        except (TypeError, ValueError) as exc:
            raise GatherPlanError(str(exc)) from exc
        object.__setattr__(self, "buffer_id", buf_id)
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "element_type", vt)


@dataclass(frozen=True, slots=True)
class NestingInfo:
    """In-place allocation of a movable scalar inside a gather buffer."""

    buffer_id: int
    element_index: int


@dataclass(frozen=True, slots=True, init=False)
class GatherCopy:
    """Single-hop scalar copy into a gather buffer slot."""

    dest_buffer_id: int
    source: Endpoint
    dest_index: int
    element_type: ValueType

    def __init__(
        self,
        dest_buffer_id: int,
        source: Endpoint,
        dest_index: int,
        element_type: ValueType | str,
    ) -> None:
        vt = coerce_value_type_input(element_type, context="GatherCopy element_type")
        object.__setattr__(self, "dest_buffer_id", dest_buffer_id)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "dest_index", dest_index)
        object.__setattr__(self, "element_type", vt)


@dataclass(frozen=True, slots=True, init=False)
class CopySourceGroup:
    """Per-buffer grouping of copies from one canonical source, retaining trigger links."""

    dest_buffer_id: int
    source: Endpoint
    dest_indices: tuple[int, ...]
    element_type: ValueType
    original_links: tuple[Link, ...]

    def __init__(
        self,
        dest_buffer_id: int,
        source: Endpoint,
        dest_indices: tuple[int, ...],
        element_type: ValueType | str,
        original_links: tuple[Link, ...],
    ) -> None:
        vt = coerce_value_type_input(element_type, context="CopySourceGroup element_type")
        object.__setattr__(self, "dest_buffer_id", dest_buffer_id)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "dest_indices", dest_indices)
        object.__setattr__(self, "element_type", vt)
        object.__setattr__(self, "original_links", original_links)


@dataclass(frozen=True, slots=True)
class GatherAllocationPlan:
    """Complete deterministic gather allocation plan across all buffers.

    Ordering: ``nesting_allocations`` by ``(buffer_id, element_index)``,
    ``copy_operations`` by ``(dest_buffer_id, dest_index)``, and ``copy_source_groups``
    by ``(dest_buffer_id, dest_indices[0])`` — all strictly increasing.
    """

    nesting_allocations: Mapping[Endpoint, NestingInfo] = _EMPTY_NESTING
    copy_operations: tuple[GatherCopy, ...] = ()
    copy_source_groups: tuple[CopySourceGroup, ...] = ()

    def get_nesting(self, ref: Link) -> NestingInfo | None:
        """Return nesting info for ``ref`` (canonicalizing ``EventRef`` via ``data_of``)."""
        return self.nesting_allocations.get(data_of(ref))


def _sort_unique_buffers(buffers: Sequence[GatherBuffer]) -> list[GatherBuffer]:
    sorted_buffers = sorted(buffers, key=lambda b: b.buffer_id)
    for prev, curr in pairwise(sorted_buffers):
        if prev.buffer_id == curr.buffer_id:
            raise GatherPlanError(f"duplicate gather buffer_id {curr.buffer_id}")
    return sorted_buffers


def _build_copy_groups(
    buf: GatherBuffer,
    canon: tuple[Endpoint, ...],
    src_to_indices: Mapping[Endpoint, Sequence[int]],
) -> list[CopySourceGroup]:
    by_src: dict[Endpoint, list[Link]] = defaultdict(list)
    seen: set[Link] = set()
    for orig_link, src in zip(buf.sources, canon, strict=True):
        if src in src_to_indices and orig_link not in seen:
            seen.add(orig_link)
            by_src[src].append(orig_link)
    return [
        CopySourceGroup(buf.buffer_id, src, tuple(indices), buf.element_type, tuple(by_src[src]))
        for src, indices in src_to_indices.items()
    ]


def plan_gather(
    buffers: Sequence[GatherBuffer],
    *,
    immovable: AbstractSet[Endpoint] = frozenset(),
) -> GatherAllocationPlan:
    """Compute the deterministic flat bag-of-scalars gather allocation plan.

    Runs in O(N log N + sum |B|) time by precomputing each buffer's count of
    distinct uncontested movable sources once before resolving conflicts.
    """
    if not buffers:
        return GatherAllocationPlan()

    # 1. Canonicalize each buffer's sources and collect per-source buffer demand.
    sorted_buffers = _sort_unique_buffers(buffers)
    canon_per_buf = [tuple(data_of(link) for link in buf.sources) for buf in sorted_buffers]
    wanted_by: dict[Endpoint, list[int]] = defaultdict(list)
    for buf_idx, canon in enumerate(canon_per_buf):
        for src in dict.fromkeys(canon):
            wanted_by[src].append(buf_idx)

    # 2. Assign uncontested movable sources and break conflicts by highest uncontested count.
    inplace_eligible_count = [0] * len(sorted_buffers)
    won_by_buf: list[set[Endpoint]] = [set() for _ in sorted_buffers]
    conflicts: list[tuple[Endpoint, list[int]]] = []
    for src, buffer_idxs in wanted_by.items():
        if src in immovable:
            continue
        if len(buffer_idxs) == 1:
            inplace_eligible_count[buffer_idxs[0]] += 1
            won_by_buf[buffer_idxs[0]].add(src)
        else:
            conflicts.append((src, buffer_idxs))

    for src, buffer_idxs in conflicts:
        # buffer_idxs is strictly ascending by buffer_id, so max() breaks ties to lowest id.
        won_by_buf[max(buffer_idxs, key=inplace_eligible_count.__getitem__)].add(src)

    # 3. Emit first-occurrence in-place nestings and single-hop copies for all other slots.
    nesting_allocations: dict[Endpoint, NestingInfo] = {}
    copy_operations: list[GatherCopy] = []
    copy_source_groups: list[CopySourceGroup] = []
    for buf_idx, buf in enumerate(sorted_buffers):
        canon = canon_per_buf[buf_idx]
        pending_nest = won_by_buf[buf_idx]
        buf_copy_groups: dict[Endpoint, list[int]] = defaultdict(list)
        for pos, src in enumerate(canon):
            if src in pending_nest:
                pending_nest.remove(src)
                nesting_allocations[src] = NestingInfo(buf.buffer_id, pos)
            else:
                copy_operations.append(GatherCopy(buf.buffer_id, src, pos, buf.element_type))
                buf_copy_groups[src].append(pos)
        if buf_copy_groups:
            copy_source_groups.extend(_build_copy_groups(buf, canon, buf_copy_groups))

    return GatherAllocationPlan(
        nesting_allocations=MappingProxyType(nesting_allocations),
        copy_operations=tuple(copy_operations),
        copy_source_groups=tuple(copy_source_groups),
    )


def _first_positions_by_buffer(
    canon_by_id: Mapping[int, tuple[Endpoint, ...]],
) -> dict[int, dict[Endpoint, int]]:
    return {
        buf_id: {canon[i]: i for i in range(len(canon) - 1, -1, -1)}
        for buf_id, canon in canon_by_id.items()
    }


def _validate_nestings(
    plan: GatherAllocationPlan,
    buffers_by_id: Mapping[int, GatherBuffer],
    canon_by_id: Mapping[int, tuple[Endpoint, ...]],
    first_pos_by_id: Mapping[int, Mapping[Endpoint, int]],
    immovable: AbstractSet[Endpoint],
) -> set[tuple[int, int]]:
    """Verify nesting immovables, bounds, slot uniqueness, ordering, and first occurrence."""
    nested_slots: set[tuple[int, int]] = set()
    prev_nest: tuple[int, int] | None = None
    for src, info in plan.nesting_allocations.items():
        if src in immovable:
            raise GatherPlanError(f"immovable source {src!r} nested in plan")
        buf_id = _require_int_coord(info.buffer_id, "nesting buffer_id")
        pos = _require_int_coord(info.element_index, "nesting element_index")
        if buf_id not in buffers_by_id:
            raise GatherPlanError(f"nested source {src!r} targets unknown buffer_id {buf_id}")
        canon = canon_by_id[buf_id]
        if not (0 <= pos < len(canon)):
            raise GatherPlanError(f"nested source {src!r} index {pos} out of range for {buf_id}")
        coord = (buf_id, pos)
        if coord in nested_slots:
            raise GatherPlanError(f"multiple sources nest in slot {coord}: {src!r}")
        if prev_nest is not None and coord <= prev_nest:
            raise GatherPlanError(f"nesting_allocations not strictly increasing: {coord}")
        if canon[pos] != src:
            raise GatherPlanError(f"nested {src!r} at {coord} does not match {canon[pos]!r}")
        first = first_pos_by_id[buf_id][src]
        if pos != first:
            raise GatherPlanError(f"nested {src!r} at {pos}, first occurrence is {first}")
        nested_slots.add(coord)
        prev_nest = coord
    return nested_slots


def _validate_copies(
    plan: GatherAllocationPlan,
    sorted_buffers: Sequence[GatherBuffer],
    buffers_by_id: Mapping[int, GatherBuffer],
    canon_by_id: Mapping[int, tuple[Endpoint, ...]],
    nested_slots: AbstractSet[tuple[int, int]],
) -> dict[int, dict[Endpoint, list[int]]]:
    """Verify copy ordering, validity, mutual exclusion with nesting, and full slot coverage."""
    copied_slots: set[tuple[int, int]] = set()
    copies_by_buf_src: dict[int, dict[Endpoint, list[int]]] = defaultdict(lambda: defaultdict(list))
    prev_copy: tuple[int, int] | None = None
    for copy in plan.copy_operations:
        buf_id = _require_int_coord(copy.dest_buffer_id, "copy dest_buffer_id")
        pos = _require_int_coord(copy.dest_index, "copy dest_index")
        coord = (buf_id, pos)
        if prev_copy is not None and coord < prev_copy:
            raise GatherPlanError(f"copy_operations not sorted: {coord} follows {prev_copy}")
        dest_buf = buffers_by_id.get(buf_id)
        if dest_buf is None:
            raise GatherPlanError(f"copy_operation targets unknown buffer_id {buf_id}")
        canon = canon_by_id[buf_id]
        if not (0 <= pos < len(canon)):
            raise GatherPlanError(f"copy_operation index {pos} out of range for {buf_id}")
        if coord in copied_slots:
            raise GatherPlanError(f"duplicate copy_operation targeting slot {coord}")
        if coord in nested_slots:
            raise GatherPlanError(f"slot {coord} is both nested and copied")
        if copy.source != canon[pos]:
            raise GatherPlanError(f"copy at {coord} has source {copy.source!r} != {canon[pos]!r}")
        if copy.element_type != dest_buf.element_type:
            raise GatherPlanError(f"copy at {coord} has element_type {copy.element_type!r}")
        copied_slots.add(coord)
        copies_by_buf_src[buf_id][copy.source].append(pos)
        prev_copy = coord

    if len(nested_slots) + len(copied_slots) != sum(len(c) for c in canon_by_id.values()):
        covered = nested_slots | copied_slots
        for buf in sorted_buffers:
            for pos in range(len(canon_by_id[buf.buffer_id])):
                if (buf.buffer_id, pos) not in covered:
                    raise GatherPlanError(f"slot {(buf.buffer_id, pos)} neither nested nor copied")

    return copies_by_buf_src


def _validate_conflict_winners(
    plan: GatherAllocationPlan,
    sorted_buffers: Sequence[GatherBuffer],
    buffers_by_id: Mapping[int, GatherBuffer],
    canon_by_id: Mapping[int, tuple[Endpoint, ...]],
    first_pos_by_id: Mapping[int, Mapping[Endpoint, int]],
    immovable: AbstractSet[Endpoint],
) -> None:
    """Independently recompute uncontested scores and check every movable source's winner."""
    wanted_by: dict[Endpoint, list[int]] = defaultdict(list)
    for buf in sorted_buffers:
        for src in dict.fromkeys(canon_by_id[buf.buffer_id]):
            if src not in immovable:
                wanted_by[src].append(buf.buffer_id)
    eligible_score = dict.fromkeys(buffers_by_id, 0)
    for wanting_ids in wanted_by.values():
        if len(wanting_ids) == 1:
            eligible_score[wanting_ids[0]] += 1
    for src, wanting_ids in wanted_by.items():
        winner_id = max(wanting_ids, key=eligible_score.__getitem__)
        expected = NestingInfo(winner_id, first_pos_by_id[winner_id][src])
        actual = plan.nesting_allocations.get(src)
        if actual is None:
            raise GatherPlanError(f"movable source {src!r} missing from nesting_allocations")
        if actual != expected:
            raise GatherPlanError(f"{src!r} nested at {actual!r}, expected winner {expected!r}")


def _validate_copy_source_groups(
    plan: GatherAllocationPlan,
    buffers_by_id: Mapping[int, GatherBuffer],
    canon_by_id: Mapping[int, tuple[Endpoint, ...]],
    copies_by_buf_src: Mapping[int, Mapping[Endpoint, Sequence[int]]],
) -> None:
    """Verify CopySourceGroup ordering, uniqueness, partition equality, and original_links."""
    seen_groups: set[tuple[int, Endpoint]] = set()
    prev_group: tuple[int, int] | None = None
    for group in plan.copy_source_groups:
        buf_id = _require_int_coord(group.dest_buffer_id, "copy_source_group dest_buffer_id")
        if not group.dest_indices:
            raise GatherPlanError(f"copy_source_group for {group.source!r} has empty dest_indices")
        indices = tuple(
            _require_int_coord(idx, "copy_source_group dest_index") for idx in group.dest_indices
        )
        key = (buf_id, group.source)
        if key in seen_groups:
            raise GatherPlanError(f"duplicate copy_source_group for {key}")
        g_coord = (buf_id, indices[0])
        if prev_group is not None and g_coord <= prev_group:
            raise GatherPlanError(f"copy_source_groups not ordered by key: {g_coord}")
        seen_groups.add(key)
        prev_group = g_coord

    expected_groups = tuple(
        g
        for buf_id, src_to_indices in copies_by_buf_src.items()
        for g in _build_copy_groups(buffers_by_id[buf_id], canon_by_id[buf_id], src_to_indices)
    )
    if plan.copy_source_groups != expected_groups:
        for a, e in zip(plan.copy_source_groups, expected_groups, strict=False):
            if a != e and a.original_links != e.original_links and (
                a.dest_buffer_id, a.source, a.dest_indices, a.element_type
            ) == (e.dest_buffer_id, e.source, e.dest_indices, e.element_type):
                raise GatherPlanError(f"copy_source_group original_links mismatch: {a} != {e}")
        raise GatherPlanError("copy_source_groups do not exactly partition copy_operations")


def validate_gather_plan(
    plan: GatherAllocationPlan,
    buffers: Sequence[GatherBuffer],
    *,
    immovable: AbstractSet[Endpoint] = frozenset(),
) -> None:
    """Independently verify all structural and semantic invariants of a gather plan."""
    sorted_buffers = _sort_unique_buffers(buffers)
    buffers_by_id = {b.buffer_id: b for b in sorted_buffers}
    canon_by_id = {b.buffer_id: tuple(data_of(link) for link in b.sources) for b in sorted_buffers}
    first_pos_by_id = _first_positions_by_buffer(canon_by_id)

    nested_slots = _validate_nestings(
        plan, buffers_by_id, canon_by_id, first_pos_by_id, immovable
    )
    copies_by_buf_src = _validate_copies(
        plan, sorted_buffers, buffers_by_id, canon_by_id, nested_slots
    )
    _validate_conflict_winners(
        plan, sorted_buffers, buffers_by_id, canon_by_id, first_pos_by_id, immovable
    )
    _validate_copy_source_groups(plan, buffers_by_id, canon_by_id, copies_by_buf_src)
