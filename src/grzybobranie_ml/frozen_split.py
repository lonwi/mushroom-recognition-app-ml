"""frozen_split: keep a previously computed split and place only the appended rows.

Why (15.12.2026, decision by Wojtek): the splitter recomputes the whole split, and adding
113 rows to the HF manifest moved 20,529 of the 91,449 existing split rows to another split.
For the HF revision e14a78d9 the split of revision bf2b19c4 is therefore frozen:

* the base assignment is a committed, salt-free extract of the bf2b19c4 split
  manifest: configs/frozen_split_bf2b19c4.parquet (columns path, split; checked by
  SHA-256). It never contains the salt;
* every row present in the base keeps its split exactly (train / val / test / ood);
* a row that is not in the base is placed by an explicit rule for its set:
  - train: always train; refused if the row shares a dedup cluster (sha256 /
    original_sha256) with an existing val or test row;
  - observation: the split of the row's observation among the base rows (train / val /
    test); refused if the observation is unknown or spread over several splits;
  - author: the split of the row's split group (connected component of author and
    observation, as built by the pipeline) among the base rows; refused if the group is
    unseen in the base or spread over several splits;
* rows outside the 67-class head (reserve, e.g. tricholoma_pardinum) are not in the split
  manifest, exactly as in the normal pipeline;
* afterwards the leak invariants are checked and any violation fails the run: no group, author
  or observation spans train/val/test, no sha256 / original_sha256 spans splits, no base row
  changed its split, no base row disappeared or appeared.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SPLIT_NAMES = ("train", "val", "test")
RULE_MODES = ("train", "observation", "author")


class FrozenSplitError(ValueError):
    """The frozen split cannot be applied without violating a rule or an invariant."""

    def __init__(self, problems: list[dict[str, Any]]) -> None:
        super().__init__(f"{len(problems)} frozen-split problem(s)")
        self.problems = problems


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_base_assignment(
    path: str | Path, expected_sha256: str | None = None
) -> dict[str, str]:
    """path -> split (train/val/test/ood) from a previous split manifest."""
    import pyarrow.parquet as pq

    if expected_sha256 and sha256_file(path) != expected_sha256:
        raise FrozenSplitError(
            [{"problem": "base_manifest_sha256_mismatch", "path": str(path)}]
        )
    table = pq.read_table(path, columns=["path", "split"])
    out: dict[str, str] = {}
    for p, s in zip(table["path"].to_pylist(), table["split"].to_pylist(), strict=True):
        if p in out:
            raise FrozenSplitError(
                [{"problem": "base_manifest_duplicate_path", "path": p}]
            )
        out[p] = s
    return out


def _s(v: Any) -> str:
    return "" if v is None else str(v)


def assign_frozen(
    kept: list[dict[str, Any]],
    ood: list[dict[str, Any]],
    base: dict[str, str],
    rules: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Set split on every row of kept; return a report. Raises FrozenSplitError."""
    problems: list[dict[str, Any]] = []
    base_pool = {p: s for p, s in base.items() if s in SPLIT_NAMES}
    base_ood = {p for p, s in base.items() if s == "ood"}

    kept_paths = {_s(r["path"]) for r in kept}
    ood_paths = {_s(r["path"]) for r in ood}
    missing = sorted(set(base_pool) - kept_paths)
    if missing:
        problems.append(
            {
                "problem": "base_rows_missing_from_pool",
                "count": len(missing),
                "examples": missing[:10],
            }
        )
    missing_ood = sorted(base_ood - ood_paths)
    if missing_ood:
        problems.append(
            {
                "problem": "base_ood_rows_missing",
                "count": len(missing_ood),
                "examples": missing_ood[:10],
            }
        )
    old_ood_now_pool = sorted(base_ood & kept_paths)
    if old_ood_now_pool:
        problems.append(
            {
                "problem": "base_ood_row_now_in_pool",
                "count": len(old_ood_now_pool),
                "examples": old_ood_now_pool[:10],
            }
        )

    # observation -> splits among base rows (kept rows only)
    obs_splits: dict[str, set[str]] = defaultdict(set)
    for r in kept:
        p = _s(r["path"])
        obs = _s(r["observation_id"]).strip()
        if p in base_pool and obs:
            obs_splits[obs].add(base_pool[p])

    # split group -> splits among base rows
    group_splits: dict[str, set[str]] = defaultdict(set)
    for r in kept:
        p = _s(r["path"])
        if p in base_pool:
            group_splits[_s(r.get("group_key"))].add(base_pool[p])

    # dedup clusters: sha values of existing val/test rows
    eval_sha: dict[str, set[str]] = {"sha256": set(), "original_sha256": set()}
    for r in kept:
        p = _s(r["path"])
        if base_pool.get(p) in ("val", "test"):
            for col, values in eval_sha.items():
                values.add(_s(r[col]))

    placed: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    new_rows = 0
    for r in kept:
        p = _s(r["path"])
        if p in base_pool:
            r["split"] = base_pool[p]
            continue
        new_rows += 1
        set_name = _s(r["set"])
        rule = rules.get(set_name)
        if rule is None:
            problems.append(
                {"problem": "new_row_without_rule", "path": p, "set": set_name}
            )
            continue
        mode = rule.get("mode")
        if mode == "train":
            shared = [col for col in eval_sha if _s(r[col]) in eval_sha[col]]
            if shared:
                problems.append(
                    {
                        "problem": "train_rule_row_in_dedup_cluster_with_val_or_test",
                        "path": p,
                        "columns": shared,
                    }
                )
                continue
            r["split"] = "train"
        elif mode == "observation":
            obs = _s(r["observation_id"]).strip()
            splits = obs_splits.get(obs, set())
            if not obs or not splits:
                problems.append(
                    {
                        "problem": "observation_not_in_base",
                        "path": p,
                        "observation_id": obs,
                    }
                )
                continue
            if len(splits) > 1:
                problems.append(
                    {
                        "problem": "observation_spans_splits_in_base",
                        "path": p,
                        "observation_id": obs,
                        "splits": sorted(splits),
                    }
                )
                continue
            r["split"] = next(iter(splits))
        elif mode == "author":
            g = _s(r.get("group_key"))
            splits = group_splits.get(g, set())
            if not g or not splits:
                problems.append(
                    {
                        "problem": "author_group_not_in_base",
                        "path": p,
                        "author_key": _s(r.get("author_key")),
                    }
                )
                continue
            if len(splits) > 1:
                problems.append(
                    {
                        "problem": "author_group_spans_splits_in_base",
                        "path": p,
                        "splits": sorted(splits),
                    }
                )
                continue
            r["split"] = next(iter(splits))
        else:
            problems.append(
                {"problem": "unknown_rule_mode", "set": set_name, "mode": mode}
            )
            continue
        placed[set_name][r["split"]] += 1

    if problems:
        raise FrozenSplitError(problems)

    violations = check_invariants(kept, base_pool)
    if violations:
        raise FrozenSplitError(violations)
    return {
        "base_rows": len(base_pool),
        "base_ood_rows": len(base_ood),
        "new_rows": new_rows,
        "new_rows_by_set_and_split": {
            k: dict(sorted(v.items())) for k, v in sorted(placed.items())
        },
        "rules": rules,
    }


def check_invariants(
    kept: Sequence[dict[str, Any]], base_pool: dict[str, str]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    changed = [
        _s(r["path"])
        for r in kept
        if _s(r["path"]) in base_pool and r["split"] != base_pool[_s(r["path"])]
    ]
    if changed:
        out.append(
            {
                "problem": "base_row_changed_split",
                "count": len(changed),
                "examples": changed[:10],
            }
        )
    for col, skip_empty in (
        ("group_key", False),
        ("author_key", False),
        ("observation_id", True),
        ("sha256", False),
        ("original_sha256", False),
    ):
        seen: dict[str, set[str]] = defaultdict(set)
        for r in kept:
            v = _s(r.get(col)).strip()
            if skip_empty and not v:
                continue
            seen[v].add(r["split"])
        bad = sorted(v for v, s in seen.items() if len(s) > 1)
        if bad:
            out.append(
                {
                    "problem": f"{col}_spans_splits",
                    "count": len(bad),
                    "examples": bad[:10],
                }
            )
    return out
