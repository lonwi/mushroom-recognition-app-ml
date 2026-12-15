"""prepare_data: manifest -> filtered, deduplicated, leak-free split manifest + reports.

Implements DATA_CONTRACT.md §5 and docs/decisions/2026-11-28-split-and-training-decisions.md.
Reads only manifest_768.parquet (and the UI exclusion CSV) of the pinned HF revision; images are
not downloaded or hashed in this step.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from grzybobranie_ml.licenses import LicenseError, LicenseMap
from grzybobranie_ml.split import (
    ALGORITHM_VERSION,
    SPLITS,
    assign_splits,
    build_groups,
    is_fallback_token,
    load_salt,
    observation_token,
    salt_fingerprint,
    salt_path_from_env,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OOD_SET = "ood-v1"
MAX_SIDE = 768
EXPECTED_RECIPE = "jpeg_q85_max768_v1"
REQUIRED_COLUMNS = (
    "path",
    "sha256",
    "original_sha256",
    "species_slug",
    "observation_id",
    "author_key",
    "license",
    "license_url",
    "source",
    "width",
    "height",
    "set",
    "recipe",
)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
COMPONENT_IMAGE_SHARE_WARN = 0.05
COMPONENT_SPECIES_OBS_SHARE_WARN = 0.25
EXAMPLES = 20


@dataclass
class ClassSpec:
    slug: str
    high_stakes: bool
    threshold: int


@dataclass
class PrepareResult:
    status: str
    report: dict[str, Any]
    rows: list[dict[str, Any]] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "OK"


def load_classes(path: str | Path) -> list[ClassSpec]:
    """Read the 67-class head list from configs/pokrycie-67.csv (`class`, `high_stakes`, `prog`)."""
    specs: list[ClassSpec] = []
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            slug = (row.get("class") or "").strip()
            if not slug:
                raise ValueError(f"{path}: empty class slug")
            hs = (row.get("high_stakes") or "").strip().lower() == "true"
            expected = 55 if hs else 40
            prog = int((row.get("prog") or str(expected)).strip())
            if prog != expected:
                raise ValueError(
                    f"{path}: {slug} prog={prog} disagrees with high_stakes={hs}"
                )
            specs.append(ClassSpec(slug, hs, prog))
    slugs = [s.slug for s in specs]
    if len(set(slugs)) != len(slugs):
        raise ValueError(f"{path}: duplicate class slugs")
    return specs


def load_ui_exclusions(path: str | Path) -> list[str]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "path" not in reader.fieldnames:
            raise ValueError(f"{path}: expected a `path` column")
        return [(r["path"] or "").strip() for r in reader if (r["path"] or "").strip()]


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    schema_names = set(pq.read_schema(path).names)
    missing = [c for c in REQUIRED_COLUMNS if c not in schema_names]
    if missing:
        raise ValueError(f"manifest {path} is missing columns: {missing}")
    return pq.read_table(path, columns=list(REQUIRED_COLUMNS)).to_pylist()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _s(v: Any) -> str:
    return "" if v is None else str(v)


def _validate(rows: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    errors: dict[str, list[str]] = defaultdict(list)
    seen_paths: set[str] = set()
    for r in rows:
        path = _s(r.get("path")).strip()
        if not path:
            errors["empty_path"].append(repr(r.get("original_sha256")))
            continue
        if path in seen_paths:
            errors["duplicate_path"].append(path)
        seen_paths.add(path)
        for col in ("sha256", "original_sha256"):
            if not _HEX64.match(_s(r.get(col))):
                errors[f"bad_{col}"].append(path)
        is_ood = _s(r.get("set")) == OOD_SET
        if not _s(r.get("species_slug")).strip() and not is_ood:
            errors["empty_species_slug"].append(path)
        for col in ("author_key", "license", "source", "set"):
            if not _s(r.get(col)).strip():
                errors[f"empty_{col}"].append(path)
        try:
            w, h = int(r.get("width")), int(r.get("height"))
            if w <= 0 or h <= 0 or max(w, h) > MAX_SIDE:
                errors["bad_dimensions"].append(path)
        except (TypeError, ValueError):
            errors["bad_dimensions"].append(path)
        if _s(r.get("recipe")) != EXPECTED_RECIPE:
            errors["unexpected_recipe"].append(path)
    return errors


def _own_clusters(rows: Sequence[dict[str, Any]]) -> list[list[int]]:
    """Exact-duplicate clusters (union of sha256 and original_sha256); members sorted by path.

    Only clusters with at least two members are returned.
    """
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[tuple[str, str], int] = {}
    for i, r in enumerate(rows):
        for col in ("sha256", "original_sha256"):
            key = (col, _s(r[col]))
            if key in first:
                a, b = find(first[key]), find(i)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[key] = i
    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(len(rows)):
        clusters[find(i)].append(i)
    out = [m for m in clusters.values() if len(m) > 1]
    for m in out:
        m.sort(key=lambda i: _s(rows[i]["path"]))
    out.sort(key=lambda m: _s(rows[m[0]]["path"]))
    return out


def _pairs(
    rows: Sequence[dict[str, Any]], members: Sequence[int]
) -> list[tuple[str, str]]:
    return [(_s(rows[i]["author_key"]), rows[i]["obs_token"]) for i in members]


def _dedup(
    rows: list[dict[str, Any]], *, drop_label_conflicts: bool
) -> tuple[list[dict[str, Any]], dict[str, Any], list[list[tuple[str, str]]]]:
    """Own exact dedup over sha256 and original_sha256; keep the smallest path.

    Also returns, for every multi-row cluster, the ``(author_key, obs_token)`` pairs of all
    members (kept and dropped). The splitter unions those pairs into one component so two
    observations that shared a duplicate photo cannot land in different splits.
    """
    clusters = _own_clusters(rows)
    in_cluster = {i for m in clusters for i in m}
    kept = [r for i, r in enumerate(rows) if i not in in_cluster]
    dropped_dup = 0
    conflict_rows = 0
    conflict_examples: list[dict[str, Any]] = []
    extra_unions: list[list[tuple[str, str]]] = []
    multi_obs_clusters = 0
    distinct_obs_linked = 0
    for members in clusters:
        pairs = _pairs(rows, members)
        extra_unions.append(pairs)
        n_obs = len({p[1] for p in pairs})
        if n_obs > 1:
            multi_obs_clusters += 1
            distinct_obs_linked += n_obs
        labels = {_s(rows[i]["species_slug"]) for i in members}
        if drop_label_conflicts and len(labels) > 1:
            conflict_rows += len(members)
            conflict_examples.append(
                {
                    "paths": [_s(rows[i]["path"]) for i in members],
                    "species": sorted(labels),
                    "observation_ids": [_s(rows[i]["observation_id"]) for i in members],
                }
            )
            continue
        kept.append(rows[members[0]])
        dropped_dup += len(members) - 1
    kept.sort(key=lambda r: _s(r["path"]))
    stats = {
        "duplicate_clusters": len(clusters),
        "dropped_duplicates": dropped_dup,
        "dropped_label_conflict_rows": conflict_rows,
        "label_conflicts": conflict_examples,
        "clusters_linking_distinct_observations": multi_obs_clusters,
        "observations_in_multi_obs_clusters": distinct_obs_linked,
    }
    return kept, stats, extra_unions


SIDECAR_COLUMNS = ("path", "sha256", "dup_group", "keep", "reason")
CONFLICT_REASON = "label_conflict"


def load_dedup_sidecar(path: str | Path) -> list[dict[str, Any]]:
    """Read data/dedup/duplicates_*.csv (path, sha256, dup_group, keep, reason)."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in SIDECAR_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: dedup sidecar is missing columns {missing}")
        out = []
        for row in reader:
            keep = (row["keep"] or "").strip().lower()
            if keep not in {"true", "false"}:
                raise ValueError(f"{path}: invalid keep value {row['keep']!r}")
            out.append(
                {
                    "path": (row["path"] or "").strip(),
                    "sha256": (row["sha256"] or "").strip(),
                    "dup_group": (row["dup_group"] or "").strip(),
                    "keep": keep == "true",
                    "reason": (row["reason"] or "").strip(),
                }
            )
        return out


def _check_sidecar(
    sidecar: Sequence[dict[str, Any]], by_path: dict[str, dict[str, Any]]
) -> dict[str, list[str]]:
    """Structural checks of the sidecar against the manifest. Empty dict = valid."""
    errors: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in sidecar:
        path = e["path"]
        if path in seen:
            errors["duplicate_path"].append(path)
        seen.add(path)
        row = by_path.get(path)
        if row is None:
            errors["path_not_in_manifest"].append(path)
            continue
        if _s(row["sha256"]) != e["sha256"]:
            errors["sha256_mismatch"].append(path)
        if not e["dup_group"]:
            errors["empty_dup_group"].append(path)
        groups[e["dup_group"]].append(e)
    for g, members in sorted(groups.items()):
        rows = [by_path[m["path"]] for m in members if m["path"] in by_path]
        keeps = [m for m in members if m["keep"]]
        conflict = {m["reason"] for m in members} == {CONFLICT_REASON}
        species = {_s(r["species_slug"]) for r in rows}
        if len(members) < 2:
            errors["group_smaller_than_2"].append(g)
        if len(keeps) > 1:
            errors["group_with_multiple_keeps"].append(g)
        if conflict and keeps:
            errors["label_conflict_group_with_keep"].append(g)
        if not conflict and not keeps:
            errors["group_without_keep"].append(g)
        if not conflict and len(species) > 1:
            errors["species_mismatch_without_conflict_reason"].append(g)
        if len({_s(r["set"]) == OOD_SET for r in rows}) > 1:
            errors["group_crosses_ood"].append(g)
    return errors


def _dedup_sidecar(
    rows: list[dict[str, Any]], side: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any], list[list[tuple[str, str]]]]:
    """Apply the data agent's sidecar (authoritative) to one pool and cross-check own dedup.

    Observations that share a duplicate photo are unioned BEFORE keep=false rows are dropped.
    The union also covers own-detected clusters, so a duplicate the sidecar missed can never
    straddle two splits.
    """
    idx = {_s(r["path"]): i for i, r in enumerate(rows)}
    groups: dict[str, list[int]] = defaultdict(list)
    absent = 0
    for e in side.values():
        i = idx.get(e["path"])
        if i is None:
            absent += 1
        else:
            groups[e["dup_group"]].append(i)

    drop: set[int] = set()
    unions: list[list[tuple[str, str]]] = []
    conflict_rows = 0
    conflict_examples: list[dict[str, Any]] = []
    multi_obs = 0
    obs_linked = 0
    dropped_dup = 0
    sidecar_clusters = 0
    for g in sorted(groups):
        # members outside this pool (e.g. removed earlier) are simply absent
        members_all = sorted(groups[g], key=lambda i: _s(rows[i]["path"]))
        pairs = _pairs(rows, members_all)
        if len(members_all) > 1:
            sidecar_clusters += 1
            unions.append(pairs)
            n_obs = len({p[1] for p in pairs})
            if n_obs > 1:
                multi_obs += 1
                obs_linked += n_obs
        reasons = {side[_s(rows[i]["path"])]["reason"] for i in members_all}
        for i in members_all:
            if not side[_s(rows[i]["path"])]["keep"]:
                drop.add(i)
        if reasons == {CONFLICT_REASON}:
            conflict_rows += len(members_all)
            conflict_examples.append(
                {
                    "dup_group": g,
                    "paths": [_s(rows[i]["path"]) for i in members_all],
                    "species": sorted(
                        {_s(rows[i]["species_slug"]) for i in members_all}
                    ),
                    "observation_ids": [
                        _s(rows[i]["observation_id"]) for i in members_all
                    ],
                }
            )
        else:
            dropped_dup += sum(
                1 for i in members_all if not side[_s(rows[i]["path"])]["keep"]
            )

    # cross-check against our own sha256 / original_sha256 clustering
    own = _own_clusters(rows)
    own_sets = {frozenset(_s(rows[i]["path"]) for i in m) for m in own}
    side_sets = {
        frozenset(_s(rows[i]["path"]) for i in m) for m in groups.values() if len(m) > 1
    }
    own_drop: set[str] = set()
    for m in own:
        labels = {_s(rows[i]["species_slug"]) for i in m}
        if len(labels) > 1:
            own_drop.update(_s(rows[i]["path"]) for i in m)
        else:
            own_drop.update(_s(rows[i]["path"]) for i in m[1:])
    side_drop = {_s(rows[i]["path"]) for i in drop}
    for m in own:  # unions through own clusters too (leak safety)
        unions.append(_pairs(rows, m))
    cross = {
        "own_clusters": len(own),
        "sidecar_groups_in_pool": len(side_sets),
        "groups_only_in_own": len(own_sets - side_sets),
        "groups_only_in_sidecar": len(side_sets - own_sets),
        "dropped_by_sidecar": len(side_drop),
        "dropped_by_own": len(own_drop),
        "own_would_drop_but_sidecar_keeps": len(own_drop - side_drop),
        "sidecar_drops_but_own_keeps": len(side_drop - own_drop),
        "sidecar_rows_of_other_pool": absent,
        "identical": own_sets == side_sets and own_drop == side_drop,
        "examples": {
            "groups_only_in_own": [
                sorted(x) for x in sorted(own_sets - side_sets, key=sorted)[:EXAMPLES]
            ],
            "groups_only_in_sidecar": [
                sorted(x) for x in sorted(side_sets - own_sets, key=sorted)[:EXAMPLES]
            ],
            "own_would_drop_but_sidecar_keeps": sorted(own_drop - side_drop)[:EXAMPLES],
            "sidecar_drops_but_own_keeps": sorted(side_drop - own_drop)[:EXAMPLES],
        },
    }
    kept = sorted(
        (r for i, r in enumerate(rows) if i not in drop), key=lambda r: _s(r["path"])
    )
    stats = {
        "source": "sidecar",
        "duplicate_clusters": sidecar_clusters,
        "dropped_duplicates": dropped_dup,
        "dropped_label_conflict_rows": conflict_rows,
        "label_conflicts": conflict_examples,
        "clusters_linking_distinct_observations": multi_obs,
        "observations_in_multi_obs_clusters": obs_linked,
        "cross_check_own_dedup": cross,
    }
    return kept, stats, unions


def _component_warnings(
    rows: Sequence[dict[str, Any]], obs_per_species: dict[str, int]
) -> list[dict[str, Any]]:
    total = len(rows)
    images: Counter[str] = Counter()
    obs_by: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for r in rows:
        images[r["group_key"]] += 1
        obs_by[r["group_key"]][r["species_slug"]].add(r["obs_token"])
    warnings: list[dict[str, Any]] = []
    for g in sorted(images):
        share = images[g] / total if total else 0.0
        if share > COMPONENT_IMAGE_SHARE_WARN:
            warnings.append(
                {
                    "kind": "component_image_share",
                    "group_key": g,
                    "images": images[g],
                    "share": round(share, 4),
                }
            )
        for s, obs in sorted(obs_by[g].items()):
            sshare = len(obs) / obs_per_species[s]
            if sshare > COMPONENT_SPECIES_OBS_SHARE_WARN:
                warnings.append(
                    {
                        "kind": "component_species_obs_share",
                        "group_key": g,
                        "species": s,
                        "observations": len(obs),
                        "share": round(sshare, 4),
                    }
                )
    return warnings


def prepare(
    manifest_rows: Sequence[dict[str, Any]],
    classes: Sequence[ClassSpec],
    license_map: LicenseMap,
    ui_exclusion_paths: Iterable[str],
    salt: bytes,
    *,
    excluded_species: Iterable[str] = (),
    dedup_sidecar: Sequence[dict[str, Any]] | None = None,
    assume_inaturalist_cc40: bool = False,
    meta: dict[str, Any] | None = None,
    frozen: dict[str, Any] | None = None,
) -> PrepareResult:
    """Pure pipeline: no I/O. Returns status, output rows and the report dictionary."""
    report: dict[str, Any] = {
        "algorithm": ALGORITHM_VERSION,
        "license_map": license_map.version,
        "salt_fingerprint": salt_fingerprint(salt),
        **(meta or {}),
    }
    failures: list[dict[str, Any]] = []
    rows = [dict(r) for r in manifest_rows]
    report["rows_in"] = len(rows)
    report["rows_in_by_set"] = dict(
        sorted(Counter(_s(r.get("set")) for r in rows).items())
    )
    report["file_verification"] = "skipped: images are not downloaded in this step"

    # 1. validation
    errors = _validate(rows)
    report["validation"] = {
        k: {"count": len(v), "examples": v[:EXAMPLES]}
        for k, v in sorted(errors.items())
    }
    if errors:
        failures.append({"step": "validation", "errors": sorted(errors)})
        return _finish("FAILED", report, failures)

    # 2. licences
    lic_errors: dict[str, int] = Counter()
    lic_examples: dict[str, list[str]] = defaultdict(list)
    assumed_cc40: Counter[str] = Counter()
    for r in rows:
        try:
            info = license_map.normalize(
                _s(r["license"]),
                _s(r["license_url"]),
                _s(r["source"]) if assume_inaturalist_cc40 else None,
            )
        except LicenseError as exc:
            msg = str(exc)
            lic_errors[msg] += 1
            if len(lic_examples[msg]) < 5:
                lic_examples[msg].append(_s(r["path"]))
            continue
        r["license_spdx"] = info.spdx
        r["license_family"] = info.family
        r["license_version_unknown"] = info.version_unknown
        r["license_ui_ok"] = info.ui_license_ok
        r["license_version_assumed"] = info.version_assumed
        if info.version_assumed:
            assumed_cc40[info.family] += 1
    report["license_assumptions"] = {
        "inaturalist_unversioned_cc_as_4.0": {
            "enabled": assume_inaturalist_cc40,
            "applied_to_rows": sum(assumed_cc40.values()),
            "by_family": dict(sorted(assumed_cc40.items())),
            "note": (
                "When enabled: source=inaturalist, no usable license_url, unversioned "
                "CC-BY / CC-BY-NC / CC-BY-SA treated as version 4.0. Disabled for the "
                "2168f572 pin because license_url was refreshed on HF; rows that still "
                "lack a URL stay LicenseRef-*-unversioned and are training-only."
            ),
        }
    }
    if lic_errors:
        report["license_errors"] = [
            {"error": k, "count": v, "examples": lic_examples[k]}
            for k, v in sorted(lic_errors.items())
        ]
        failures.append({"step": "license", "errors": sorted(lic_errors)})
        return _finish("FAILED", report, failures)

    ui_excl = set(ui_exclusion_paths)
    manifest_paths = {_s(r["path"]) for r in rows}
    for r in rows:
        r["is_ood"] = _s(r["set"]) == OOD_SET
        r["license_url_missing"] = not _s(r["license_url"]).strip()
        r["ui_allowed"] = (
            bool(r["license_ui_ok"])
            and not r["license_url_missing"]
            and _s(r["path"]) not in ui_excl
        )
    report["ui_exclusions"] = {
        "listed": len(ui_excl),
        "matched_in_manifest": len(ui_excl & manifest_paths),
        "not_in_manifest": sorted(ui_excl - manifest_paths)[:EXAMPLES],
    }
    missing_url = [r for r in rows if r["license_url_missing"]]
    report["license_url_missing"] = {
        "rows": len(missing_url),
        "rule": "empty license_url => training-only, never ui_allowed",
        "ui_excluded_by_rule": sum(1 for r in missing_url if r["license_ui_ok"]),
        "paths": [
            {
                "path": _s(r["path"]),
                "license": _s(r["license"]),
                "source": _s(r["source"]),
                "set": _s(r["set"]),
            }
            for r in sorted(missing_url, key=lambda r: _s(r["path"]))[:EXAMPLES]
        ],
    }
    report["tdm_optout"] = "unknown (no column in manifest)"

    ood = [r for r in rows if r["is_ood"]]
    train_pool = [r for r in rows if not r["is_ood"]]

    # 3. ood-v1 disjointness by original_sha256 (and non-empty observation_id)
    ood_orig = {_s(r["original_sha256"]) for r in ood}
    ood_obs = {_s(r["observation_id"]).strip() for r in ood} - {""}
    by_orig = [r for r in train_pool if _s(r["original_sha256"]) in ood_orig]
    by_obs = [
        r
        for r in train_pool
        if _s(r["original_sha256"]) not in ood_orig
        and _s(r["observation_id"]).strip() in ood_obs
    ]
    removed = {id(r) for r in by_orig} | {id(r) for r in by_obs}
    train_pool = [r for r in train_pool if id(r) not in removed]
    overlap_after = sum(1 for r in train_pool if _s(r["original_sha256"]) in ood_orig)
    report["ood_disjointness"] = {
        "ood_rows": len(ood),
        "removed_by_original_sha256": len(by_orig),
        "removed_by_observation_id": len(by_obs),
        "examples": [_s(r["path"]) for r in (by_orig + by_obs)[:EXAMPLES]],
        "overlap_after_filter": overlap_after,
    }
    if overlap_after:  # pragma: no cover - defensive
        failures.append({"step": "ood_disjointness", "overlap": overlap_after})
        return _finish("FAILED", report, failures)

    # 4. exact dedup (union observations that share a duplicate photo, then drop copies)
    def _attach_obs(rows_: list[dict[str, Any]]) -> None:
        for r in rows_:
            r["obs_token"] = observation_token(
                _s(r["observation_id"]), _s(r["source"]), _s(r["original_sha256"])
            )

    _attach_obs(train_pool)
    _attach_obs(ood)
    if dedup_sidecar is None:
        train_pool, dedup_train, dup_unions = _dedup(
            train_pool, drop_label_conflicts=True
        )
        ood, dedup_ood, _ = _dedup(ood, drop_label_conflicts=False)
        dedup_source = "own (sha256 / original_sha256), no sidecar given"
    else:
        by_path = {_s(r["path"]): r for r in rows}
        side_errors = _check_sidecar(dedup_sidecar, by_path)
        if side_errors:
            report["dedup"] = {
                "source": "sidecar",
                "errors": {
                    k: {"count": len(v), "examples": v[:EXAMPLES]}
                    for k, v in sorted(side_errors.items())
                },
            }
            failures.append({"step": "dedup_sidecar", "errors": sorted(side_errors)})
            return _finish("FAILED", report, failures)
        side = {e["path"]: e for e in dedup_sidecar}
        train_pool, dedup_train, dup_unions = _dedup_sidecar(train_pool, side)
        ood, dedup_ood, _ = _dedup_sidecar(ood, side)
        dedup_source = "sidecar (authoritative), cross-checked against own dedup"
    report["dedup"] = {
        "source": dedup_source,
        "training_pool": dedup_train,
        "ood": dedup_ood,
        "near_duplicates": "skipped: no similarity data (no pHash) in the manifest",
        "label_conflict_policy": (
            "clusters with conflicting species_slug are dropped in full "
            "(conservative). Known case: boletus_pinophilus/567847444 "
            "(inat:314398340) vs boletus_reticulatus/567846205 (inat:314398341)."
        ),
    }

    # 5. head classes (K=67) from configs/pokrycie-67.csv; never filtered by `set`
    head = {c.slug: c for c in classes}
    excluded = set(excluded_species)
    unknown_excluded = sorted(excluded - set(head))
    if unknown_excluded:
        failures.append(
            {"step": "classes", "unknown_excluded_species": unknown_excluded}
        )
        return _finish("FAILED", report, failures)
    kept, reserve, operator_excluded = [], [], []
    for r in train_pool:
        slug = _s(r["species_slug"])
        if slug in excluded:
            operator_excluded.append(r)
        elif slug in head:
            kept.append(r)
        else:
            reserve.append(r)
    reserve_by: dict[str, Counter[str]] = defaultdict(Counter)
    for r in reserve:
        reserve_by[_s(r["species_slug"])][_s(r["set"])] += 1
    report["reserve"] = {
        "rows": len(reserve),
        "species": len(reserve_by),
        "by_species": {
            s: {"rows": sum(c.values()), "by_set": dict(sorted(c.items()))}
            for s, c in sorted(reserve_by.items())
        },
    }
    report["operator_excluded"] = {
        "species": sorted(excluded),
        "rows": len(operator_excluded),
    }
    ood_in_head = Counter(
        _s(r["species_slug"]) for r in ood if _s(r["species_slug"]) in head
    )
    report["ood_rows_with_head_slug"] = dict(sorted(ood_in_head.items()))
    report["rows_after_filters"] = len(kept)

    # 6. 55/40 thresholds on the whole filtered set
    per_class = Counter(_s(r["species_slug"]) for r in kept)
    thresholds = {}
    for c in classes:
        if c.slug in excluded:
            continue
        total = per_class.get(c.slug, 0)
        thresholds[c.slug] = {
            "high_stakes": c.high_stakes,
            "threshold": c.threshold,
            "images_after_filters": total,
            "passes": total >= c.threshold,
        }
    report["thresholds"] = thresholds
    below = sorted(s for s, t in thresholds.items() if not t["passes"])
    if below:
        failures.append({"step": "thresholds", "species_below_threshold": below})

    # 7. split
    obs_tokens = [r["obs_token"] for r in kept]
    report["observation_ids"] = {
        "empty_in_filtered_set": sum(1 for t in obs_tokens if is_fallback_token(t)),
        "fallback": "anon:<source>:<original_sha256[:16]> (grouping only)",
    }
    group_keys = build_groups(
        [_s(r["author_key"]) for r in kept], obs_tokens, extra_unions=dup_unions
    )
    for r, g in zip(kept, group_keys, strict=True):
        r["group_key"] = g
    report["groups"] = len(set(group_keys))

    if failures:
        # Thresholds failed: still check split feasibility so the report lists everything.
        pre = assign_splits(
            [r["species_slug"] for r in kept], obs_tokens, group_keys, salt
        )
        if not pre.ok:
            failures.append(_split_failures(pre))
        return _finish("FAILED", report, failures)

    if frozen is None:
        res = assign_splits(
            [r["species_slug"] for r in kept], obs_tokens, group_keys, salt
        )
        report["split_targets"] = res.targets
        if not res.ok:
            failures.append(_split_failures(res))
            return _finish("FAILED", report, failures)

        for r in kept:
            r["split"] = res.group_split[r["group_key"]]
    else:
        # Frozen split: keep the base assignment, place only appended rows by rules.
        from grzybobranie_ml import frozen_split as fs

        try:
            base = fs.load_base_assignment(
                frozen["base_manifest"], frozen.get("base_manifest_sha256")
            )
            report["frozen_split"] = {
                "base_revision": frozen.get("base_revision"),
                "base_manifest": str(frozen["base_manifest"]),
                "base_manifest_sha256": fs.sha256_file(frozen["base_manifest"]),
                **fs.assign_frozen(kept, ood, base, frozen["rules"]),
            }
        except fs.FrozenSplitError as exc:
            report["frozen_split"] = {
                "base_revision": frozen.get("base_revision"),
                "problems": exc.problems,
            }
            failures.append({"step": "frozen_split", "problems": exc.problems})
            return _finish("FAILED", report, failures)

    labels = sorted({_s(r["species_slug"]) for r in kept})
    index = {s: i for i, s in enumerate(labels)}

    if frozen is None:
        obs_per_species = res.obs_per_species
    else:
        obs_sets: dict[str, set[str]] = defaultdict(set)
        for r in kept:
            obs_sets[_s(r["species_slug"])].add(r["obs_token"])
        obs_per_species = {k: len(v) for k, v in obs_sets.items()}
    report["warnings"] = _component_warnings(kept, obs_per_species)
    report["largest_components"] = _largest_components(kept)
    report["anomalies"] = _anomalies(kept)
    leaks = _leak_check(kept)
    report["leak_check"] = leaks
    if any(leaks.values()):  # pragma: no cover - guaranteed by grouping
        failures.append({"step": "leak_check", **leaks})
        return _finish("FAILED", report, failures)

    report["per_species"] = _per_species(kept, thresholds)
    report["split_totals"] = _split_totals(kept)
    report["licenses"] = _license_breakdown(kept, ood)

    out_rows: list[dict[str, Any]] = []
    for r in kept:
        out_rows.append(_out_row(r, r["split"], index.get(_s(r["species_slug"]))))
    for r in ood:
        out_rows.append(_out_row(r, "ood", None))
    out_rows.sort(key=lambda r: (r["split"], r["path"]))
    return _finish("OK", report, failures, out_rows, labels)


def _largest_components(
    rows: Sequence[dict[str, Any]], top: int = 10
) -> list[dict[str, Any]]:
    images: Counter[str] = Counter(r["group_key"] for r in rows)
    split_of = {r["group_key"]: r["split"] for r in rows}
    total = len(rows)
    return [
        {
            "group_key": g,
            "images": k,
            "share": round(k / total, 4),
            "split": split_of[g],
        }
        for g, k in sorted(images.items(), key=lambda x: (-x[1], x[0]))[:top]
    ]


def _anomalies(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    species_of: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        species_of[r["obs_token"]].add(_s(r["species_slug"]))
    mixed = sorted(o for o, sp in species_of.items() if len(sp) > 1)
    return {
        "mixed_species_observations": len(mixed),
        "examples": [
            {"observation": o, "species": sorted(species_of[o])}
            for o in mixed[:EXAMPLES]
        ],
    }


def _split_failures(res: Any) -> dict[str, Any]:
    return {
        "step": "split",
        "species": [
            {
                "species": f.species,
                "reason": f.reason,
                "observations": f.observations,
                "groups": f.groups,
            }
            for f in res.failures
        ],
    }


def _leak_check(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    def multi(col: str, skip_empty: bool = False) -> int:
        seen: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            v = _s(r[col]).strip()
            if skip_empty and not v:
                continue
            seen[v].add(r["split"])
        return sum(1 for v in seen.values() if len(v) > 1)

    return {
        "author_key_in_multiple_splits": multi("author_key"),
        "observation_id_in_multiple_splits": multi("observation_id", skip_empty=True),
        "group_in_multiple_splits": multi("group_key"),
        "sha256_in_multiple_splits": multi("sha256"),
        "original_sha256_in_multiple_splits": multi("original_sha256"),
    }


def _per_species(
    rows: Sequence[dict[str, Any]], thresholds: dict[str, Any]
) -> dict[str, Any]:
    acc: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: {sp: {"images": 0, "obs": set(), "authors": set()} for sp in SPLITS}
    )
    for r in rows:
        cell = acc[r["species_slug"]][r["split"]]
        cell["images"] += 1
        cell["obs"].add(r["obs_token"])
        cell["authors"].add(_s(r["author_key"]))
    out: dict[str, Any] = {}
    for s in sorted(acc):
        out[s] = {
            "high_stakes": thresholds[s]["high_stakes"],
            "threshold": thresholds[s]["threshold"],
            "images_after_filters": thresholds[s]["images_after_filters"],
            "train_images": acc[s]["train"]["images"],
            **{
                sp: {
                    "images": acc[s][sp]["images"],
                    "observations": len(acc[s][sp]["obs"]),
                    "authors": len(acc[s][sp]["authors"]),
                }
                for sp in SPLITS
            },
        }
    return out


def _split_totals(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    total = len(rows)
    total_obs = len({r["obs_token"] for r in rows})
    for sp in SPLITS:
        sub = [r for r in rows if r["split"] == sp]
        out[sp] = {
            "images": len(sub),
            "image_share": round(len(sub) / total, 4) if total else 0.0,
            "observations": len({r["obs_token"] for r in sub}),
            "observation_share": round(
                len({r["obs_token"] for r in sub}) / total_obs, 4
            )
            if total_obs
            else 0.0,
            "authors": len({_s(r["author_key"]) for r in sub}),
            "groups": len({r["group_key"] for r in sub}),
        }
    return out


def _license_breakdown(
    rows: Sequence[dict[str, Any]], ood: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "training_by_family": dict(
            sorted(Counter(r["license_family"] for r in rows).items())
        ),
        "training_by_spdx": dict(
            sorted(Counter(r["license_spdx"] for r in rows).items())
        ),
        "training_version_unknown": sum(
            1 for r in rows if r["license_version_unknown"]
        ),
        "training_version_assumed_inat_cc40": sum(
            1 for r in rows if r.get("license_version_assumed")
        ),
        "training_license_url_missing": sum(
            1 for r in rows if r["license_url_missing"]
        ),
        "training_ui_allowed": sum(1 for r in rows if r["ui_allowed"]),
        "training_ui_excluded_by_list": sum(
            1 for r in rows if r["license_ui_ok"] and not r["ui_allowed"]
        ),
        "ood_by_family": dict(
            sorted(Counter(r["license_family"] for r in ood).items())
        ),
    }


def _out_row(r: dict[str, Any], split: str, class_index: int | None) -> dict[str, Any]:
    return {
        "path": _s(r["path"]),
        "sha256": _s(r["sha256"]),
        "original_sha256": _s(r["original_sha256"]),
        "species_slug": _s(r["species_slug"]),
        "class_index": class_index,
        "split": split,
        "set": _s(r["set"]),
        "is_ood": bool(r["is_ood"]),
        "source": _s(r["source"]),
        "observation_id": _s(r["observation_id"]),
        "author_key": _s(r["author_key"]),
        "group_key": r.get("group_key"),
        "license": _s(r["license"]),
        "license_spdx": r["license_spdx"],
        "license_family": r["license_family"],
        "license_version_unknown": bool(r["license_version_unknown"]),
        "license_url_missing": bool(r["license_url_missing"]),
        "ui_allowed": bool(r["ui_allowed"]),
        "width": int(r["width"]),
        "height": int(r["height"]),
    }


def _finish(
    status: str,
    report: dict[str, Any],
    failures: list[dict[str, Any]],
    rows: list[dict[str, Any]] | None = None,
    labels: list[str] | None = None,
) -> PrepareResult:
    report["status"] = status
    report["failures"] = failures
    return PrepareResult(
        status=status, report=report, rows=rows or [], labels=labels or []
    )


# ---------------------------------------------------------------------------------------------
# Reports and CLI


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# prepare_data report",
        "",
        f"- Status: **{report.get('status')}**",
        f"- HF revision: `{report.get('hf_revision', '?')}`",
        f"- Manifest SHA-256: `{report.get('manifest_sha256', '?')}`",
        f"- Algorithm: `{report.get('algorithm')}`, licence map: `{report.get('license_map')}`",
        f"- Salt fingerprint: `{report.get('salt_fingerprint')}`",
        (
            f"- Rows in: {report.get('rows_in')}; after filters (67 classes): "
            f"{report.get('rows_after_filters', '-')}"
        ),
        f"- File verification: {report.get('file_verification')}",
        "",
    ]
    if report.get("failures"):
        lines += [
            "## Failures",
            "",
            "```json",
            json.dumps(report["failures"], indent=2),
            "```",
            "",
        ]
    if "split_totals" in report:
        lines += [
            "## Split totals",
            "",
            "| split | images | share | observations | authors |",
        ]
        lines += ["|---|---:|---:|---:|---:|"]
        for sp, t in report["split_totals"].items():
            lines.append(
                f"| {sp} | {t['images']} | {t['image_share']} | {t['observations']} "
                f"| {t['authors']} |"
            )
        lines.append("")
    if "per_species" in report:
        lines += [
            "## Per species",
            "",
            (
                "| species | hs | total | thr | train img/obs/auth | val img/obs/auth "
                "| test img/obs/auth |"
            ),
            "|---|---|---:|---:|---|---|---|",
        ]
        for s, v in report["per_species"].items():
            cells = [
                f"{v[sp]['images']}/{v[sp]['observations']}/{v[sp]['authors']}"
                for sp in SPLITS
            ]
            lines.append(
                f"| {s} | {'yes' if v['high_stakes'] else ''} | {v['images_after_filters']} "
                f"| {v['threshold']} | " + " | ".join(cells) + " |"
            )
        lines.append("")
    for key in (
        "ood_disjointness",
        "dedup",
        "licenses",
        "ui_exclusions",
        "observation_ids",
        "operator_excluded",
        "ood_rows_with_head_slug",
        "warnings",
        "largest_components",
        "anomalies",
        "license_assumptions",
        "license_url_missing",
    ):
        if key in report:
            lines += [
                f"## {key}",
                "",
                "```json",
                json.dumps(report[key], indent=2),
                "```",
                "",
            ]
    if "reserve" in report:
        res = report["reserve"]
        lines += [
            "## reserve (species outside the 67-class head)",
            "",
            f"{res['rows']} rows in {res['species']} species; details in split_report.json.",
            "",
        ]
    return "\n".join(lines) + "\n"


def write_outputs(result: PrepareResult, out_dir: Path) -> list[Path]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    rep = out_dir / "split_report.json"
    rep.write_text(
        json.dumps(result.report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = out_dir / "split_report.md"
    md.write_text(render_markdown(result.report), encoding="utf-8")
    written += [rep, md]
    manifest_out = out_dir / "split_manifest.parquet"
    labels_out = out_dir / "labels.json"
    if result.ok:
        table = pa.Table.from_pylist(result.rows)
        pq.write_table(table, manifest_out)
        labels_out.write_text(
            json.dumps(
                {"source": "configs/pokrycie-67.csv", "classes": result.labels},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        written += [manifest_out, labels_out]
    else:
        for stale in (manifest_out, labels_out):
            if stale.exists():
                stale.unlink()
    return written


def _fetch(repo: str, revision: str, filenames: Sequence[str], local_dir: Path) -> None:
    from huggingface_hub import hf_hub_download

    for name in filenames:
        hf_hub_download(
            repo, name, repo_type="dataset", revision=revision, local_dir=str(local_dir)
        )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m grzybobranie_ml.prepare_data", description=__doc__
    )
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "data.json"))
    ap.add_argument(
        "--manifest", help="local manifest_768.parquet (default: data/hf_raw/<rev>/)"
    )
    ap.add_argument("--ui-exclusions", help="local train_only_over_3.csv")
    ap.add_argument(
        "--dedup-sidecar",
        help="local data/dedup/duplicates_*.csv (default: from configs/data.json)",
    )
    ap.add_argument(
        "--fetch",
        action="store_true",
        help="download manifest + UI list at the pinned revision",
    )
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "splits"))
    ap.add_argument(
        "--frozen-base",
        help="override configs/data.json frozen_split.base_manifest (previous split manifest)",
    )
    ap.add_argument(
        "--exclude-species",
        action="append",
        default=[],
        help="operator decision: drop a head species (recorded in the report)",
    )
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    revision = cfg["hf_dataset_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        print(
            "hf_dataset_revision must be a full 40-character commit SHA",
            file=sys.stderr,
        )
        return 2
    raw_dir = REPO_ROOT / "data" / "hf_raw" / revision
    if args.fetch:
        _fetch(
            cfg["hf_dataset_repo"],
            revision,
            [
                cfg["manifest"],
                cfg["ui_exclusions"],
                *([cfg["dedup_sidecar"]] if cfg.get("dedup_sidecar") else []),
            ],
            raw_dir,
        )
    manifest_path = Path(args.manifest) if args.manifest else raw_dir / cfg["manifest"]
    ui_path = (
        Path(args.ui_exclusions)
        if args.ui_exclusions
        else raw_dir / cfg["ui_exclusions"]
    )

    sidecar_path: Path | None = None
    if args.dedup_sidecar:
        sidecar_path = Path(args.dedup_sidecar)
    elif cfg.get("dedup_sidecar"):
        sidecar_path = raw_dir / cfg["dedup_sidecar"]

    salt_path = salt_path_from_env()
    salt = load_salt(salt_path)
    classes = load_classes(REPO_ROOT / cfg["classes_csv"])
    lic = LicenseMap.load(REPO_ROOT / cfg["license_map"])
    meta = {
        "hf_repo": cfg["hf_dataset_repo"],
        "hf_revision": revision,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "ui_exclusions_path": str(ui_path),
        "ui_exclusions_sha256": sha256_file(ui_path),
        "classes_csv": cfg["classes_csv"],
    }
    sidecar = None
    if sidecar_path is not None:
        meta["dedup_sidecar_path"] = str(sidecar_path)
        meta["dedup_sidecar_sha256"] = sha256_file(sidecar_path)
        sidecar = load_dedup_sidecar(sidecar_path)
    frozen = None
    if cfg.get("frozen_split"):
        frozen = dict(cfg["frozen_split"])
        base_path = Path(args.frozen_base or frozen["base_manifest"])
        if not base_path.is_absolute():
            base_path = REPO_ROOT / base_path
        frozen["base_manifest"] = base_path
        if not base_path.is_file():
            print(f"frozen split base manifest not found: {base_path}", file=sys.stderr)
            return 2
    rows = read_manifest(manifest_path)
    result = prepare(
        rows,
        classes,
        lic,
        load_ui_exclusions(ui_path),
        salt,
        excluded_species=args.exclude_species,
        dedup_sidecar=sidecar,
        assume_inaturalist_cc40=bool(cfg.get("assume_inaturalist_cc40", False)),
        meta=meta,
        frozen=frozen,
    )
    written = write_outputs(result, Path(args.out))
    print(f"status: {result.status}")
    for p in written:
        print(f"wrote {p}")
    if not result.ok:
        print(json.dumps(result.report["failures"], indent=2), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
