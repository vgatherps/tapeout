"""Flat bag-of-scalars gather allocation planner and independent verifier.

Under Tapeout's typed ``struct Board`` model, every ``TensorGather`` source is a
scalar and a gather buffer is never itself a gather source. Nesting is therefore
single-level, copies are single-hop, and all locations are typed element indices
(requiring zero byte-size or ``TypeRegistry`` information):

    Slot ``p`` of buffer ``B`` holds canonical source ``e`` IN-PLACE iff ``e`` is
    movable (``e not in immovable``), ``B`` is ``e``'s winner buffer, and ``p`` is
    ``e``'s first occurrence in ``B``. Every other slot receives a single-hop copy
    from ``e``.

When two or more buffers want the same movable source ``e``, the buffer with the
most distinct in-place-eligible sources (sources wanted by exactly one buffer and
not immovable) wins; ties break to the lower ``buffer_id``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from types import MappingProxyType

from tapeout.ir.refs import ExternalRef, Link, OutputRef, data_of

type Endpoint = OutputRef | ExternalRef

_EMPTY_NESTING: Mapping[Endpoint, NestingInfo] = MappingProxyType({})


class GatherPlanError(ValueError):
    """Raised when gather planner inputs or an allocation plan are invalid."""


@dataclass(frozen=True, slots=True)
class GatherBuffer:
    """One dense gather destination buffer and its ordered scalar sources."""

    buffer_id: int
    sources: tuple[Link, ...]
    element_type: str

    def __post_init__(self) -> None:
        if isinstance(self.buffer_id, bool) or self.buffer_id < 0:
            raise GatherPlanError(
                f"GatherBuffer buffer_id must be a non-negative int, got {self.buffer_id!r}"
            )
        if not self.sources:
            raise GatherPlanError(
                f"GatherBuffer {self.buffer_id} must have at least one source"
            )
        if not self.element_type:
            raise GatherPlanError(
                f"GatherBuffer {self.buffer_id} element_type must be non-empty"
            )


@dataclass(frozen=True, slots=True)
class NestingInfo:
    """In-place allocation of a movable scalar inside a gather buffer."""

    buffer_id: int
    element_index: int


@dataclass(frozen=True, slots=True)
class GatherCopy:
    """Single-hop scalar copy into a gather buffer slot."""

    source: Endpoint
    dest_buffer_id: int
    dest_index: int
    element_type: str


@dataclass(frozen=True, slots=True)
class CopySourceGroup:
    """Deduplicated per-buffer source grouping for scheduler dependency attachment.

    Groups all ``GatherCopy`` operations targeting ``dest_buffer_id`` from the same
    canonical ``source``, preserving ascending ``dest_indices``.
    """

    dest_buffer_id: int
    source: Endpoint
    dest_indices: tuple[int, ...]
    element_type: str


@dataclass(frozen=True, slots=True)
class GatherAllocationPlan:
    """Complete deterministic gather allocation plan across all buffers.

    - ``nesting_allocations`` is ordered deterministically by ``(buffer_id, element_index)``.
    - ``copy_operations`` is ordered by ascending ``(dest_buffer_id, dest_index)``.
    - ``copy_source_groups`` is ordered by ascending ``(dest_buffer_id, dest_indices[0])``.
    """

    nesting_allocations: Mapping[Endpoint, NestingInfo] = field(
        default_factory=lambda: _EMPTY_NESTING
    )
    copy_operations: tuple[GatherCopy, ...] = ()
    copy_source_groups: tuple[CopySourceGroup, ...] = ()

    def get_nesting(self, ref: Link) -> NestingInfo | None:
        """Return nesting info for ``ref`` (canonicalizing ``EventRef`` via ``data_of``)."""
        return self.nesting_allocations.get(data_of(ref))


def plan_gather(
    buffers: Sequence[GatherBuffer],
    *,
    immovable: AbstractSet[Endpoint] = frozenset(),
) -> GatherAllocationPlan:
    """Compute the deterministic flat bag-of-scalars gather allocation plan.

    Runs in $O(N \\log N + \\sum |B|)$ time (linear in total slot count after sorting
    buffers by ascending ``buffer_id``) by precomputing each buffer's distinct
    in-place-eligible source count once prior to conflict resolution.
    """
    if not buffers:
        return GatherAllocationPlan()

    seen_ids: set[int] = set()
    for buf in buffers:
        if buf.buffer_id in seen_ids:
            raise GatherPlanError(f"duplicate gather buffer_id {buf.buffer_id}")
        seen_ids.add(buf.buffer_id)

    sorted_buffers = sorted(buffers, key=lambda b: b.buffer_id)

    # Canonicalize sources and record which buffers (by index into sorted_buffers,
    # strictly ascending) want each distinct canonical source.
    wanted_by: dict[Endpoint, list[int]] = {}
    canon_sources_per_buf: list[tuple[Endpoint, ...]] = []

    for buf_idx, buf in enumerate(sorted_buffers):
        canon = tuple(data_of(link) for link in buf.sources)
        canon_sources_per_buf.append(canon)
        for src in dict.fromkeys(canon):
            wanting = wanted_by.get(src)
            if wanting is None:
                wanted_by[src] = [buf_idx]
            else:
                wanting.append(buf_idx)

    # Precompute distinct in-place-eligible source count per buffer in O(sum |B|):
    # a source is in-place-eligible iff it is movable and wanted by exactly one buffer.
    # Uncontested movable sources immediately win their sole wanting buffer; contested
    # sources are resolved after all counts are finalized.
    inplace_eligible_count = [0] * len(sorted_buffers)
    won_by_buf: list[set[Endpoint]] = [set() for _ in sorted_buffers]
    conflicts: list[tuple[Endpoint, list[int]]] = []

    if immovable:
        for src, buffer_idxs in wanted_by.items():
            if src in immovable:
                continue
            if len(buffer_idxs) == 1:
                only_idx = buffer_idxs[0]
                inplace_eligible_count[only_idx] += 1
                won_by_buf[only_idx].add(src)
            else:
                conflicts.append((src, buffer_idxs))
    else:
        for src, buffer_idxs in wanted_by.items():
            if len(buffer_idxs) == 1:
                only_idx = buffer_idxs[0]
                inplace_eligible_count[only_idx] += 1
                won_by_buf[only_idx].add(src)
            else:
                conflicts.append((src, buffer_idxs))

    for src, buffer_idxs in conflicts:
        best = buffer_idxs[0]
        best_count = inplace_eligible_count[best]
        for idx in buffer_idxs[1:]:
            count = inplace_eligible_count[idx]
            if count > best_count:
                best_count = count
                best = idx
        won_by_buf[best].add(src)

    # Single deterministic pass over sorted buffers and slots builds nesting,
    # copy_operations, and copy_source_groups in O(sum |B|).
    nesting_allocations: dict[Endpoint, NestingInfo] = {}
    copy_operations: list[GatherCopy] = []
    copy_source_groups: list[CopySourceGroup] = []

    for buf_idx, buf in enumerate(sorted_buffers):
        buf_id = buf.buffer_id
        elem_type = buf.element_type
        canon = canon_sources_per_buf[buf_idx]
        pending_nest = won_by_buf[buf_idx]
        buf_copy_groups: dict[Endpoint, list[int]] = {}

        for pos, src in enumerate(canon):
            if pending_nest and src in pending_nest:
                pending_nest.remove(src)
                nesting_allocations[src] = NestingInfo(buf_id, pos)
            else:
                copy_operations.append(GatherCopy(src, buf_id, pos, elem_type))
                indices = buf_copy_groups.get(src)
                if indices is None:
                    buf_copy_groups[src] = [pos]
                else:
                    indices.append(pos)

        for src, indices in buf_copy_groups.items():
            copy_source_groups.append(
                CopySourceGroup(buf_id, src, tuple(indices), elem_type)
            )

    return GatherAllocationPlan(
        nesting_allocations=MappingProxyType(nesting_allocations),
        copy_operations=tuple(copy_operations),
        copy_source_groups=tuple(copy_source_groups),
    )


def validate_gather_plan(
    plan: GatherAllocationPlan,
    buffers: Sequence[GatherBuffer],
    *,
    immovable: AbstractSet[Endpoint] = frozenset(),
) -> None:
    """Independently verify all structural and semantic invariants of a gather plan.

    Checks:
      1. No immovable source appears in ``nesting_allocations``.
      2. Every nested source appears at ``(buffer_id, element_index)`` as its first
         occurrence in that buffer, and no two sources nest in the same slot.
      3. Every ``(buffer_id, pos)`` across all buffers is satisfied either by its
         exact in-place nesting or by exactly one ``GatherCopy`` with matching
         canonical source and ``element_type`` (never both, never neither).
      4. ``copy_operations`` are sorted by ascending ``(dest_buffer_id, dest_index)``.
      5. ``copy_source_groups`` exactly partition ``copy_operations`` by
         ``(dest_buffer_id, source)`` with matching ``dest_indices`` and ordering.
    """
    buffers_by_id: dict[int, GatherBuffer] = {}
    canon_by_id: dict[int, tuple[Endpoint, ...]] = {}
    # Per-buffer slot state: 0 = uncovered, 1 = nested, 2 = copied.
    slot_states: dict[int, bytearray] = {}

    for buf in buffers:
        if buf.buffer_id in buffers_by_id:
            raise GatherPlanError(f"duplicate gather buffer_id {buf.buffer_id}")
        buffers_by_id[buf.buffer_id] = buf
        canon = tuple(data_of(link) for link in buf.sources)
        canon_by_id[buf.buffer_id] = canon
        slot_states[buf.buffer_id] = bytearray(len(canon))

    # Lazily computed first occurrence index per buffer for O(sum |B|) worst-case checking.
    first_pos_by_id: dict[int, dict[Endpoint, int]] = {}

    # Invariants 1 & 2: nesting validity.
    for src, info in plan.nesting_allocations.items():
        if immovable and src in immovable:
            raise GatherPlanError(
                f"immovable source {src!r} must not appear in nesting_allocations"
            )
        buf_id = info.buffer_id
        if isinstance(buf_id, bool):
            raise GatherPlanError(
                f"nested source {src!r} buffer_id must be an int (not bool), got {buf_id!r}"
            )
        if buf_id not in buffers_by_id:
            raise GatherPlanError(
                f"nested source {src!r} targets unknown buffer_id {buf_id}"
            )
        canon = canon_by_id[buf_id]
        pos = info.element_index
        if isinstance(pos, bool):
            raise GatherPlanError(
                f"nested source {src!r} element_index must be an int (not bool), got {pos!r}"
            )
        if not (0 <= pos < len(canon)):
            raise GatherPlanError(
                f"nested source {src!r} element_index {pos} out of range "
                f"for buffer {buf_id} (len={len(canon)})"
            )
        state = slot_states[buf_id]
        if state[pos] == 1:
            raise GatherPlanError(
                f"multiple sources nest in slot ({buf_id}, {pos}): {src!r}"
            )
        actual_src = canon[pos]
        if actual_src != src:
            raise GatherPlanError(
                f"nested source {src!r} at slot ({buf_id}, {pos}) does not match "
                f"buffer source {actual_src!r}"
            )
        first_pos = first_pos_by_id.get(buf_id)
        if first_pos is None:
            first_pos = {}
            for i, s in enumerate(canon):
                if s not in first_pos:
                    first_pos[s] = i
            first_pos_by_id[buf_id] = first_pos
        expected_first = first_pos[src]
        if pos != expected_first:
            raise GatherPlanError(
                f"nested source {src!r} in buffer {buf_id} is at index "
                f"{pos}, but its first occurrence is {expected_first}"
            )
        state[pos] = 1

    # Invariants 3 & 4: copy sorting, validity, mutual exclusion with nesting, and
    # canonical copy_source_groups construction per contiguous dest_buffer_id.
    expected_groups: list[CopySourceGroup] = []
    cur_buf_id: int | None = None
    cur_elem_type = ""
    cur_buf_groups: dict[Endpoint, list[int]] = {}
    prev_buf_id: int | None = None
    prev_index = 0

    for copy in plan.copy_operations:
        buf_id = copy.dest_buffer_id
        pos = copy.dest_index
        if isinstance(buf_id, bool):
            raise GatherPlanError(
                f"copy_operation dest_buffer_id must be an int (not bool), got {buf_id!r}"
            )
        if isinstance(pos, bool):
            raise GatherPlanError(
                f"copy_operation dest_index must be an int (not bool), got {pos!r}"
            )
        if prev_buf_id is not None and (
            buf_id < prev_buf_id or (buf_id == prev_buf_id and pos < prev_index)
        ):
            raise GatherPlanError(
                f"copy_operations not sorted by (dest_buffer_id, dest_index): "
                f"({buf_id}, {pos}) follows ({prev_buf_id}, {prev_index})"
            )
        prev_buf_id = buf_id
        prev_index = pos

        dest_buf = buffers_by_id.get(buf_id)
        if dest_buf is None:
            raise GatherPlanError(
                f"copy_operation targets unknown buffer_id {buf_id}"
            )
        canon = canon_by_id[buf_id]
        if not (0 <= pos < len(canon)):
            raise GatherPlanError(
                f"copy_operation dest_index {pos} out of range "
                f"for buffer {buf_id} (len={len(canon)})"
            )
        state = slot_states[buf_id]
        cur_state = state[pos]
        if cur_state == 2:
            raise GatherPlanError(
                f"duplicate copy_operation targeting slot ({buf_id}, {pos})"
            )
        if cur_state == 1:
            raise GatherPlanError(f"slot ({buf_id}, {pos}) is both nested and copied")

        expected_src = canon[pos]
        if copy.source != expected_src:
            raise GatherPlanError(
                f"copy_operation at slot ({buf_id}, {pos}) has source {copy.source!r}, "
                f"expected {expected_src!r}"
            )
        if copy.element_type != dest_buf.element_type:
            raise GatherPlanError(
                f"copy_operation at slot ({buf_id}, {pos}) has element_type "
                f"{copy.element_type!r}, expected {dest_buf.element_type!r}"
            )
        state[pos] = 2

        if cur_buf_id != buf_id:
            if cur_buf_id is not None:
                for g_src, indices in cur_buf_groups.items():
                    expected_groups.append(
                        CopySourceGroup(cur_buf_id, g_src, tuple(indices), cur_elem_type)
                    )
            cur_buf_id = buf_id
            cur_elem_type = copy.element_type
            cur_buf_groups = {copy.source: [pos]}
        else:
            indices_list = cur_buf_groups.get(copy.source)
            if indices_list is None:
                cur_buf_groups[copy.source] = [pos]
            else:
                indices_list.append(pos)

    if cur_buf_id is not None:
        for g_src, indices in cur_buf_groups.items():
            expected_groups.append(
                CopySourceGroup(cur_buf_id, g_src, tuple(indices), cur_elem_type)
            )

    # Complete slot coverage across all buffers.
    for buf_id, state in slot_states.items():
        if 0 in state:
            pos = state.index(0)
            raise GatherPlanError(
                f"slot ({buf_id}, {pos}) (source {canon_by_id[buf_id][pos]!r}) "
                f"is neither nested nor copied"
            )

    # Invariant 5: copy_source_groups exact partition and deterministic order.
    prev_g_buf: int | None = None
    prev_g_first = 0
    seen_group_sources: set[Endpoint] = set()
    for group in plan.copy_source_groups:
        g_buf = group.dest_buffer_id
        if isinstance(g_buf, bool):
            raise GatherPlanError(
                f"copy_source_group dest_buffer_id must be an int (not bool), got {g_buf!r}"
            )
        if not group.dest_indices:
            raise GatherPlanError(
                f"copy_source_group for ({g_buf}, {group.source!r}) "
                f"has empty dest_indices"
            )
        if any(isinstance(idx, bool) for idx in group.dest_indices):
            raise GatherPlanError(
                f"copy_source_group for ({g_buf}, {group.source!r}) "
                f"dest_indices must be ints (not bool), got {group.dest_indices!r}"
            )
        g_first = group.dest_indices[0]
        if prev_g_buf is not None and (
            g_buf < prev_g_buf or (g_buf == prev_g_buf and g_first <= prev_g_first)
        ):
            raise GatherPlanError(
                f"copy_source_groups not ordered by (dest_buffer_id, dest_indices[0]): "
                f"({g_buf}, {g_first}) follows ({prev_g_buf}, {prev_g_first})"
            )
        if g_buf != prev_g_buf:
            seen_group_sources = {group.source}
        else:
            if group.source in seen_group_sources:
                raise GatherPlanError(
                    f"duplicate copy_source_group for ({g_buf}, {group.source!r})"
                )
            seen_group_sources.add(group.source)
        prev_g_buf = g_buf
        prev_g_first = g_first

    if plan.copy_source_groups != tuple(expected_groups):
        raise GatherPlanError(
            "copy_source_groups do not exactly partition copy_operations by "
            "(dest_buffer_id, source)"
        )
