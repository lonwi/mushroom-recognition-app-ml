"""Optional deterministic class merging (e.g. amanita_verna + amanita_virosa -> 66 classes).

Keeps WebDataset shards and labels.json (67 classes) untouched on disk: targets are
remapped on the fly in ShardStream and all downstream metadata (class weights,
high_stakes, edibility sets, dangerous look-alike pairs) is mapped through the same
ClassMergePlan.

When data.class_merge is absent or empty, no remapping is performed and existing
67-class configs and config hashes stay byte-for-byte identical.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_SLUG_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")

# Worst-case safety precedence when merging two species' edibility statuses.
_SAFETY_PRECEDENCE: dict[str, int] = {
    "śmiertelny": 5,
    "smiertelny": 5,
    "trujący": 4,
    "trujacy": 4,
    "niejadalny": 3,
    "warunkowo jadalny": 2,
    "warunkowy": 2,
    "jadalny": 1,
}


class ClassMergeError(ValueError):
    """Invalid data.class_merge specification."""


@dataclass(frozen=True)
class ClassMergePlan:
    base_labels: tuple[str, ...]
    merged_labels: tuple[str, ...]
    index_map: tuple[int, ...]
    slug_map: dict[str, str]
    groups: dict[str, tuple[str, ...]]

    @property
    def num_classes(self) -> int:
        return len(self.merged_labels)

    def map_slug(self, slug: str) -> str:
        return self.slug_map.get(slug, slug)

    def remap_index(self, idx: int) -> int:
        return self.index_map[idx]

    def remap_array(self, arr: np.ndarray) -> np.ndarray:
        lut = np.asarray(self.index_map, dtype=np.int64)
        return lut[np.asarray(arr, dtype=np.int64)]

    def remap_counts(self, counts: Sequence[int]) -> list[int]:
        if len(counts) != len(self.base_labels):
            raise ClassMergeError(
                f"counts length {len(counts)} != base_labels length {len(self.base_labels)}"
            )
        out = [0] * self.num_classes
        for old_i, n in enumerate(counts):
            out[self.index_map[old_i]] += int(n)
        return out

    def remap_high_stakes(self, hs_slugs: Iterable[str]) -> list[str]:
        return sorted({self.map_slug(s) for s in hs_slugs})

    def remap_edibility_status(self, status: Mapping[str, str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for slug, raw_st in status.items():
            mapped = self.map_slug(slug)
            st = str(raw_st).strip()
            if mapped not in out:
                out[mapped] = st
            else:
                cur_rank = _SAFETY_PRECEDENCE.get(out[mapped].lower(), 0)
                new_rank = _SAFETY_PRECEDENCE.get(st.lower(), 0)
                if new_rank > cur_rank:
                    out[mapped] = st
        return out

    def remap_toxic_edible_pairs(
        self,
        toxic: set[str],
        edible: set[str],
        pairs: Iterable[tuple[str, str]],
    ) -> tuple[set[str], set[str], list[tuple[str, str]]]:
        mapped_toxic = {self.map_slug(s) for s in toxic}
        # Safety precedence: if a merged class has any toxic member, it is not edible.
        mapped_edible = {self.map_slug(s) for s in edible} - mapped_toxic
        seen: set[frozenset[str]] = set()
        mapped_pairs: list[tuple[str, str]] = []
        for a, b in pairs:
            ma, mb = self.map_slug(a), self.map_slug(b)
            if ma == mb:
                continue
            key = frozenset((ma, mb))
            if key in seen:
                continue
            seen.add(key)
            mapped_pairs.append((ma, mb))
        return mapped_toxic, mapped_edible, mapped_pairs

    def remap_eval_pairs(
        self,
        pairs: Sequence[Mapping[str, Any]],
        status: Mapping[str, str],
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        mapped_status = self.remap_edibility_status(status)
        seen: set[frozenset[str]] = set()
        mapped_pairs: list[dict[str, Any]] = []
        for item in pairs:
            a, b = item["pair"]
            ma, mb = self.map_slug(a), self.map_slug(b)
            if ma == mb:
                continue
            key = frozenset((ma, mb))
            if key in seen:
                continue
            seen.add(key)
            mapped_pairs.append({"pair": [ma, mb], "group": item.get("group", "")})
        return mapped_pairs, mapped_status

    def remap_edibility_sets(
        self,
        edible: set[str],
        toxic: set[str],
        lethal: set[str],
    ) -> tuple[set[str], set[str], set[str]]:
        mapped_lethal = {self.map_slug(s) for s in lethal}
        mapped_toxic = {self.map_slug(s) for s in toxic} | mapped_lethal
        mapped_edible = {self.map_slug(s) for s in edible} - mapped_toxic
        return mapped_edible, mapped_toxic, mapped_lethal


def validate_class_merge_spec(
    spec: Any,
    base_labels: Sequence[str] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Validate data.class_merge mapping {target_slug: [src_slug_1, src_slug_2, ...]}."""
    if spec is None or spec == {}:
        return {}
    if not isinstance(spec, Mapping):
        raise ClassMergeError(
            "data.class_merge must be an object mapping target_slug -> [source_slugs]"
        )
    base_set = set(base_labels) if base_labels is not None else None
    groups: dict[str, tuple[str, ...]] = {}
    used_sources: set[str] = set()
    for target, sources in spec.items():
        if not isinstance(target, str) or not _SLUG_RE.match(target):
            raise ClassMergeError(f"data.class_merge: invalid target slug {target!r}")
        if (
            not isinstance(sources, list)
            or len(sources) < 2
            or not all(isinstance(s, str) for s in sources)
        ):
            raise ClassMergeError(
                f"data.class_merge[{target!r}]: must be a list of >= 2 source slugs"
            )
        if len(set(sources)) != len(sources):
            raise ClassMergeError(
                f"data.class_merge[{target!r}]: duplicate source slugs"
            )
        for s in sources:
            if s in used_sources:
                raise ClassMergeError(
                    f"data.class_merge: source slug {s!r} used more than once"
                )
            if base_set is not None and s not in base_set:
                raise ClassMergeError(
                    f"data.class_merge[{target!r}]: unknown source slug {s!r}"
                )
            used_sources.add(s)
        groups[target] = tuple(sources)
    if base_set is not None:
        unmerged = base_set - used_sources
        for target in groups:
            if target in unmerged:
                raise ClassMergeError(
                    f"data.class_merge: target slug {target!r} collides with an unmerged class"
                )
    return groups


def build_class_merge(
    base_labels: Sequence[str],
    spec: Mapping[str, Sequence[str]] | None,
) -> ClassMergePlan | None:
    """Build a ClassMergePlan from base alphabetical labels and data.class_merge."""
    groups = validate_class_merge_spec(spec, base_labels)
    if not groups:
        return None
    slug_map: dict[str, str] = {}
    for target, sources in groups.items():
        for s in sources:
            slug_map[s] = target
    merged_labels = tuple(sorted({slug_map.get(s, s) for s in base_labels}))
    merged_idx = {s: i for i, s in enumerate(merged_labels)}
    index_map = tuple(merged_idx[slug_map.get(s, s)] for s in base_labels)
    return ClassMergePlan(
        base_labels=tuple(base_labels),
        merged_labels=merged_labels,
        index_map=index_map,
        slug_map=slug_map,
        groups=groups,
    )

