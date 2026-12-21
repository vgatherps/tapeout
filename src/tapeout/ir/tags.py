"""Per-reference tags and per-node tag/unique-name state."""

from __future__ import annotations

from dataclasses import dataclass, field


class Tags:
    """Mutable tag set attached to a single user handle."""

    def __init__(self, initial: frozenset[str] | set[str] = frozenset()) -> None:
        self._tags: set[str] = set(initial)
        self._owners: tuple[TagSet, ...] = ()

    def add(self, tag: str) -> None:
        self._tags.add(tag)
        for owner in self._owners:
            owner._tags.add(tag)

    def has(self, tag: str) -> bool:
        return tag in self._tags

    def snapshot(self) -> frozenset[str]:
        return frozenset(self._tags)


class TagSet:
    """Append-only union of handle tags. The node need not retain the handles."""

    def __init__(self) -> None:
        self._tags: set[str] = set()

    def new_tags(self, initial: frozenset[str] = frozenset()) -> Tags:
        tags = Tags(initial)
        self.attach(tags)
        return tags

    def attach(self, tags: Tags) -> None:
        if self not in tags._owners:
            self._tags.update(tags._tags)
            tags._owners += (self,)

    def _include(self, tags: frozenset[str]) -> None:
        self._tags.update(tags)

    def _bind_to(self, node: TagSet) -> None:
        """Publish pending tags once and direct later writes to the same node."""
        node._tags.update(self._tags)
        self._tags = node._tags

    def all_tags(self) -> frozenset[str]:
        return frozenset(self._tags)


@dataclass
class MutableNodeState:
    """Non-structural metadata attached to a graph node (excluded from dedup keys)."""

    tag_set: TagSet = field(default_factory=TagSet)
    unique_names: list[str] = field(default_factory=list)
