import pytest

from grzybobranie_ml.split import (
    SaltError,
    assign_splits,
    build_groups,
    load_salt,
    observation_token,
    salt_fingerprint,
    salt_path_from_env,
)

SALT = b"test-salt-not-secret"


def _species_rows(
    species: str, n_obs: int, prefix: str = ""
) -> tuple[list, list, list]:
    sp, obs, auth = [], [], []
    for i in range(n_obs):
        for _img in range(2):
            sp.append(species)
            obs.append(f"inat:{prefix}{species}-{i}")
            auth.append(f"inat:{prefix}{species}-author-{i}")
    return sp, obs, auth


def _dataset() -> tuple[list, list, list]:
    sp, obs, auth = [], [], []
    for name, n in (("a", 15), ("b", 40), ("c", 100)):
        s, o, a = _species_rows(name, n)
        sp += s
        obs += o
        auth += a
    return sp, obs, auth


def test_fallback_observation_token() -> None:
    assert observation_token("inat:1", "inaturalist", "ab" * 32) == "inat:1"
    assert observation_token("", "wikimedia_commons", "0123456789abcdef" * 4) == (
        "anon:wikimedia_commons:0123456789abcdef"
    )
    assert observation_token(None, "x", "f" * 64) == "anon:x:" + "f" * 16


def test_component_grouping_author_or_observation() -> None:
    # r0-r1 share author, r1-r2 share observation -> one component; r3 alone.
    authors = ["u1", "u1", "u2", "u3"]
    obs = ["o1", "o2", "o2", "o3"]
    g = build_groups(authors, obs)
    assert g[0] == g[1] == g[2] == "author:u1"
    assert g[3] == "author:u3"


def test_split_is_deterministic_and_salt_dependent() -> None:
    sp, obs, auth = _dataset()
    groups = build_groups(auth, obs)
    r1 = assign_splits(sp, obs, groups, SALT)
    r2 = assign_splits(sp, obs, groups, SALT)
    r3 = assign_splits(sp, obs, groups, b"another-salt")
    assert r1.ok and r2.ok and r3.ok
    assert r1.group_split == r2.group_split
    assert r1.group_split != r3.group_split


def test_split_order_independent_of_input_order() -> None:
    sp, obs, auth = _dataset()
    rows = list(zip(sp, obs, auth, strict=True))[::-1]
    sp2, obs2, auth2 = (list(x) for x in zip(*rows, strict=True))
    a = assign_splits(sp, obs, build_groups(auth, obs), SALT)
    b = assign_splits(sp2, obs2, build_groups(auth2, obs2), SALT)
    assert a.group_split == b.group_split


def test_minimums_and_targets() -> None:
    sp, obs, auth = _dataset()
    res = assign_splits(sp, obs, build_groups(auth, obs), SALT)
    assert res.ok
    for split in ("train", "val", "test"):
        for s in ("a", "b", "c"):
            assert res.obs_counts[split][s] >= 5
    # 15 observations -> exactly 5/5/5
    assert {sp_: res.obs_counts[sp_]["a"] for sp_ in ("train", "val", "test")} == {
        "train": 5,
        "val": 5,
        "test": 5,
    }
    assert res.targets["val"]["c"] == 15
    assert res.targets["train"]["c"] == 70
    for split in ("train", "val", "test"):
        assert res.obs_counts[split]["c"] == res.targets[split]["c"]


def test_round_half_up_target() -> None:
    sp, obs, auth = _species_rows("x", 50)
    res = assign_splits(sp, obs, build_groups(auth, obs), SALT)
    assert res.targets["val"]["x"] == 8  # 7.5 -> 8
    assert res.targets["train"]["x"] == 34


def test_fewer_than_15_observations_fails() -> None:
    sp, obs, auth = _species_rows("tiny", 14)
    res = assign_splits(sp, obs, build_groups(auth, obs), SALT)
    assert not res.ok
    assert res.failures[0].reason == "obs<15"
    assert res.group_split == {}


def test_fewer_than_3_groups_fails() -> None:
    sp, obs, auth = _species_rows("solo", 20)
    auth = ["one-author"] * len(auth)
    res = assign_splits(sp, obs, build_groups(auth, obs), SALT)
    assert not res.ok
    assert res.failures[0].reason == "groups<3"


def test_no_candidate_fails() -> None:
    # 3 groups: 13 obs + 1 + 1 -> two splits cannot reach 5.
    sp, obs, auth = _species_rows("lop", 15)
    auth = ["big"] * 26 + ["s1", "s1", "s2", "s2"]
    res = assign_splits(sp, obs, build_groups(auth, obs), SALT)
    assert not res.ok
    assert res.failures[0].reason == "no_candidate"


def test_groups_never_straddle_splits() -> None:
    sp, obs, auth = _dataset()
    auth = [a if i % 7 else "shared-author" for i, a in enumerate(auth)]
    groups = build_groups(auth, obs)
    res = assign_splits(sp, obs, groups, SALT)
    assert res.ok
    split_of_author: dict[str, set[str]] = {}
    for a, g in zip(auth, groups, strict=True):
        split_of_author.setdefault(a, set()).add(res.group_split[g])
    assert all(len(v) == 1 for v in split_of_author.values())


def test_salt_loading(tmp_path, monkeypatch) -> None:
    p = tmp_path / "salt"
    p.write_text("abc123\n", encoding="utf-8")
    monkeypatch.setenv("GRZYBOBRANIE_SPLIT_SALT_PATH", str(p))
    assert salt_path_from_env() == p
    salt = load_salt()
    assert salt == b"abc123"
    assert len(salt_fingerprint(salt)) == 12
    monkeypatch.setenv("GRZYBOBRANIE_SPLIT_SALT_PATH", str(tmp_path / "missing"))
    with pytest.raises(SaltError) as exc:
        load_salt()
    assert "abc123" not in str(exc.value)
    empty = tmp_path / "empty"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(SaltError):
        load_salt(empty)


def test_extra_unions_merge_otherwise_disjoint_components() -> None:
    authors = ["alice", "bob", "carol"]
    obs = ["oa", "ob", "oc"]
    plain = build_groups(authors, obs)
    assert len(set(plain)) == 3
    merged = build_groups(
        authors,
        obs,
        extra_unions=[[("alice", "oa"), ("bob", "ob")]],
    )
    assert merged[0] == merged[1]
    assert merged[2] != merged[0]
