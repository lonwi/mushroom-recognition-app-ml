"""R-01 leak-free train/val/test split (docs/decisions/2026-11-28-split-and-training-decisions.md).

Groups are connected components over ``author:<author_key>`` and ``obs:<observation token>``.
Group order comes only from HMAC-SHA256(salt, group_key). Assignment is stratified per species
in unique observations: rarest species first guarantee the minimums, then targets are filled.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

ALGORITHM_VERSION = "R-01.v1"
SPLITS: tuple[str, ...] = ("train", "val", "test")
PHASE_A_ORDER: tuple[str, ...] = ("val", "test", "train")
DEFAULT_SALT_PATH = Path("~/.config/grzybobranie/split_salt")
SALT_ENV = "GRZYBOBRANIE_SPLIT_SALT_PATH"
MIN_OBS_PER_SPLIT = 5
VAL_PCT = 15
TEST_PCT = 15


class SaltError(RuntimeError):
    """Split salt missing or empty. Messages never contain the salt."""


def salt_path_from_env(environ: dict[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    raw = env.get(SALT_ENV, "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_SALT_PATH.expanduser()


def load_salt(path: Path | None = None) -> bytes:
    p = path if path is not None else salt_path_from_env()
    if not p.is_file():
        raise SaltError(f"split salt file not found: {p} (run scripts/init_env.py)")
    salt = p.read_bytes().rstrip()
    if not salt:
        raise SaltError(f"split salt file is empty: {p}")
    return salt


def salt_fingerprint(salt: bytes) -> str:
    return hashlib.sha256(salt).hexdigest()[:12]


def observation_token(
    observation_id: str | None, source: str, original_sha256: str
) -> str:
    """Grouping token: the real observation id, or the documented fallback for empty ids."""
    obs = (observation_id or "").strip()
    if obs:
        return obs
    return f"anon:{source}:{original_sha256[:16]}"


def is_fallback_token(token: str) -> bool:
    return token.startswith("anon:")


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        parent = self.parent
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def build_groups(
    author_keys: Sequence[str],
    obs_tokens: Sequence[str],
    extra_unions: Sequence[Sequence[tuple[str, str]]] | None = None,
) -> list[str]:
    """Return group_key per row: the smallest token (UTF-8 bytes order) in its component.

    ``extra_unions`` are clusters of ``(author_key, obs_token)`` pairs that must share a
    component (exact-duplicate photo clusters, including dropped copies).
    """
    if len(author_keys) != len(obs_tokens):
        raise ValueError("author_keys and obs_tokens must have equal length")
    uf = _UnionFind()
    pairs = []
    for author, obs in zip(author_keys, obs_tokens, strict=True):
        a = f"author:{author}"
        o = f"obs:{obs}"
        uf.union(a, o)
        pairs.append(a)
    if extra_unions:
        for cluster in extra_unions:
            tokens: list[str] = []
            for author, obs in cluster:
                a = f"author:{author}"
                o = f"obs:{obs}"
                uf.union(a, o)
                tokens.append(a)
            for t in tokens[1:]:
                uf.union(tokens[0], t)
    members: dict[str, list[str]] = {}
    for token in list(uf.parent):
        members.setdefault(uf.find(token), []).append(token)
    root_key = {
        root: min(tokens, key=lambda t: t.encode("utf-8"))
        for root, tokens in members.items()
    }
    return [root_key[uf.find(a)] for a in pairs]


def hmac_rank(salt: bytes, group_key: str) -> bytes:
    return hmac.new(salt, group_key.encode("utf-8"), hashlib.sha256).digest()


def _pct_round_half_up(count: int, pct: int) -> int:
    # floor(count * pct / 100 + 0.5) in integer arithmetic
    return (2 * count * pct + 100) // 200


@dataclass
class SplitFailure:
    species: str
    reason: str
    observations: int
    groups: int


@dataclass
class SplitResult:
    ok: bool
    group_split: dict[str, str] = field(default_factory=dict)
    failures: list[SplitFailure] = field(default_factory=list)
    obs_per_species: dict[str, int] = field(default_factory=dict)
    targets: dict[str, dict[str, int]] = field(default_factory=dict)
    obs_counts: dict[str, dict[str, int]] = field(default_factory=dict)


def assign_splits(
    species: Sequence[str],
    obs_tokens: Sequence[str],
    group_keys: Sequence[str],
    salt: bytes,
    *,
    min_obs: int = MIN_OBS_PER_SPLIT,
    val_pct: int = VAL_PCT,
    test_pct: int = TEST_PCT,
) -> SplitResult:
    """Assign every group to exactly one split (R-01.v1)."""
    if not (len(species) == len(obs_tokens) == len(group_keys)):
        raise ValueError("species, obs_tokens and group_keys must have equal length")

    group_obs: dict[str, dict[str, set[str]]] = {}
    for s, obs, g in zip(species, obs_tokens, group_keys, strict=True):
        group_obs.setdefault(g, {}).setdefault(s, set()).add(obs)
    n: dict[str, dict[str, int]] = {
        g: {s: len(obs) for s, obs in per.items()} for g, per in group_obs.items()
    }

    obs_total: dict[str, int] = {}
    groups_of: dict[str, list[str]] = {}
    for g, per in n.items():
        for s, k in per.items():
            obs_total[s] = obs_total.get(s, 0) + k
            groups_of.setdefault(s, []).append(g)

    rank = {g: hmac_rank(salt, g) for g in n}
    order = sorted(n, key=lambda g: (rank[g], g))
    position = {g: i for i, g in enumerate(order)}
    for members in groups_of.values():
        members.sort(key=position.__getitem__)

    result = SplitResult(ok=False, obs_per_species=dict(sorted(obs_total.items())))

    min_total = min_obs * len(SPLITS)
    for s in sorted(obs_total):
        if obs_total[s] < min_total:
            result.failures.append(
                SplitFailure(s, f"obs<{min_total}", obs_total[s], len(groups_of[s]))
            )
        elif len(groups_of[s]) < len(SPLITS):
            result.failures.append(
                SplitFailure(
                    s, f"groups<{len(SPLITS)}", obs_total[s], len(groups_of[s])
                )
            )
    if result.failures:
        return result

    targets: dict[str, dict[str, int]] = {sp: {} for sp in SPLITS}
    for s, total in obs_total.items():
        t_val = max(min_obs, _pct_round_half_up(total, val_pct))
        t_test = max(min_obs, _pct_round_half_up(total, test_pct))
        targets["val"][s] = t_val
        targets["test"][s] = t_test
        targets["train"][s] = total - t_val - t_test
    result.targets = targets

    counts: dict[str, dict[str, int]] = {
        sp: dict.fromkeys(obs_total, 0) for sp in SPLITS
    }
    remaining = dict(obs_total)
    assigned: dict[str, str] = {}

    def missing_minimum(s: str, sp_add: str | None = None, add: int = 0) -> int:
        total = 0
        for sp in SPLITS:
            c = counts[sp][s] + (add if sp == sp_add else 0)
            total += max(0, min_obs - c)
        return total

    def feasible(g: str, sp: str) -> bool:
        for s2, k in n[g].items():
            if remaining[s2] - k < missing_minimum(s2, sp, k):
                return False
        return True

    def assign(g: str, sp: str) -> None:
        assigned[g] = sp
        for s2, k in n[g].items():
            counts[sp][s2] += k
            remaining[s2] -= k

    # Phase A: guarantee minimums, rarest species first.
    for s in sorted(obs_total, key=lambda x: (obs_total[x], x)):
        for sp in PHASE_A_ORDER:
            while counts[sp][s] < min_obs:
                room = targets[sp][s] - counts[sp][s]
                first_feasible = None
                pick = None
                for g in groups_of[s]:
                    if g in assigned or not feasible(g, sp):
                        continue
                    if first_feasible is None:
                        first_feasible = g
                    if n[g][s] <= room:
                        pick = g
                        break
                pick = pick or first_feasible
                if pick is None:
                    result.failures.append(
                        SplitFailure(s, "no_candidate", obs_total[s], len(groups_of[s]))
                    )
                    return result
                assign(pick, sp)

    # Phase B: fill targets by largest relative deficit; ties train > val > test.
    for g in order:
        if g in assigned:
            continue
        best_sp = None
        best_score = None
        for sp in SPLITS:
            score = sum(
                k * (targets[sp][s2] - counts[sp][s2]) / obs_total[s2]
                for s2, k in n[g].items()
            )
            if best_score is None or score > best_score:
                best_sp, best_score = sp, score
        assign(g, best_sp)  # type: ignore[arg-type]

    for sp in SPLITS:
        for s in obs_total:
            if counts[sp][s] < min_obs:  # pragma: no cover - guaranteed by phase A
                raise AssertionError(f"minimum violated for {s} in {sp}")

    result.ok = True
    result.group_split = assigned
    result.obs_counts = counts
    return result
