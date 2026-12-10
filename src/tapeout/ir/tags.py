"""Per-reference tags and per-node tag/unique-name state."""

from __future__ import annotations

from dataclasses import dataclass, field


class Tags:
    """Mutable tag set attached to a single user handle."""

    def __init__(self, initial: frozenset[str] | set[str] = frozenset()) -> None:
        self._tags: set[str] = set(initial)

    def add(self, tag: str) -> None:
        self._tags.add(tag)

    def has(self, tag: str) -> bool:
        return tag in self._tags

    def snapshot(self) -> frozenset[str]:
        return frozenset(self._tags)


class TagSet:
    """Collection of all Tags references attached to a single graph node."""

    def __init__(self) -> None:
        self._refs: list[Tags] = []

    def new_tags(self, initial: frozenset[str] = frozenset()) -> Tags:
        tags = Tags(initial)
        self._refs.append(tags)
        return tags

    def attach(self, tags: Tags) -> None:
        """Attach an existing Tags instance (e.g. when a LazyBag materializes)."""
        if tags not in self._refs:
            self._refs.append(tags)

    def all_tags(self) -> frozenset[str]:
        out: set[str] = set()
        for ref in self._refs:
            out.update(ref.snapshot())
        return frozenset(out)


@dataclass
class MutableNodeState:
    """Non-structural metadata attached to a graph node (excluded from dedup keys)."""

    tag_set: TagSet = field(default_factory=TagSet)
    unique_names: list[str] = field(default_factory=list)
