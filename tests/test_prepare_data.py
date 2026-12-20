import hashlib
import json
from pathlib import Path

import pytest

from grzybobranie_ml import frozen_split as fs
from grzybobranie_ml.licenses import LicenseMap
from grzybobranie_ml.prepare_data import (
    ClassSpec,
    load_classes,
    load_dedup_sidecar,
    main,
    prepare,
    write_outputs,
)

ROOT = Path(__file__).resolve().parents[1]
LIC = LicenseMap.load(ROOT / "configs" / "license_map_v1.json")
SALT = b"synthetic-test-salt"
BY4 = "http://creativecommons.org/licenses/by/4.0/"


def _h(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def _row(species: str, i: int, img: int = 0, **kw: object) -> dict:
    r = {
        "path": f"images/{species}/{i:04d}_{img}.jpg",
        "sha256": _h("s", species, i, img),
        "original_sha256": _h("o", species, i, img),
        "species_slug": species,
        "observation_id": f"inat:{species}-{i}",
        "author_key": f"inaturalist:{species}-u{i}",
        "license": "CC BY",
        "license_url": BY4,
        "source": "inaturalist",
        "width": 768,
        "height": 576,
        "set": "species-65-20261117",
        "recipe": "jpeg_q85_max768_v1",
    }
    r.update(kw)
    return r


def _species(species: str, n_obs: int, imgs: int = 3, **kw: object) -> list[dict]:
    return [_row(species, i, k, **kw) for i in range(n_obs) for k in range(imgs)]


CLASSES = [ClassSpec("alpha", False, 40), ClassSpec("beta", True, 55)]


def _base() -> list[dict]:
    return _species("alpha", 20) + _species(
        "beta", 30, license="CC BY-NC", license_url=""
    )


def test_happy_path_and_determinism() -> None:
    rows = _base() + _species("reserve_sp", 5) + _species("x", 2, set="ood-v1")
    r1 = prepare(rows, CLASSES, LIC, [], SALT, assume_inaturalist_cc40=True)
    r2 = prepare(
        list(reversed(rows)), CLASSES, LIC, [], SALT, assume_inaturalist_cc40=True
    )
    assert r1.ok, r1.report["failures"]
    assert r1.rows == r2.rows
    assert r1.labels == ["alpha", "beta"]
    rep = r1.report
    assert rep["rows_in"] == len(rows)
    assert rep["rows_after_filters"] == 150
    assert rep["reserve"]["by_species"]["reserve_sp"]["rows"] == 15
    splits = {r["split"] for r in r1.rows}
    assert splits == {"train", "val", "test", "ood"}
    assert sum(1 for r in r1.rows if r["is_ood"]) == 6
    for s in ("alpha", "beta"):
        for sp in ("train", "val", "test"):
            assert rep["per_species"][s][sp]["observations"] >= 5
    assert not any(rep["leak_check"].values())
    assert rep["anomalies"]["mixed_species_observations"] == 0
    assert len(rep["largest_components"]) == 10
    assert rep["thresholds"]["beta"]["threshold"] == 55
    assert rep["licenses"]["training_version_unknown"] == 0
    assert rep["licenses"]["training_version_assumed_inat_cc40"] == 90
    assert (
        rep["license_assumptions"]["inaturalist_unversioned_cc_as_4.0"][
            "applied_to_rows"
        ]
        == 90
    )
    assert "salt" not in json.dumps(rep).replace("salt_fingerprint", "")


def test_ui_flag_license_and_exclusion_list() -> None:
    rows = _base()
    excluded = rows[0]["path"]
    res = prepare(rows, CLASSES, LIC, [excluded, "images/nope.jpg"], SALT)
    assert res.ok
    by_path = {r["path"]: r for r in res.rows}
    assert by_path[excluded]["ui_allowed"] is False
    assert by_path[rows[1]["path"]]["ui_allowed"] is True
    assert all(not r["ui_allowed"] for r in res.rows if r["species_slug"] == "beta")
    assert res.report["ui_exclusions"]["matched_in_manifest"] == 1


def test_unknown_license_fails() -> None:
    rows = _base()
    rows[3]["license"] = "GFDL"
    res = prepare(rows, CLASSES, LIC, [], SALT)
    assert res.status == "FAILED"
    assert res.report["failures"][0]["step"] == "license"
    assert res.rows == []


def test_below_threshold_fails() -> None:
    rows = _species("alpha", 20) + _species("beta", 17)  # beta: 51 < 55
    res = prepare(rows, CLASSES, LIC, [], SALT)
    assert res.status == "FAILED"
    assert res.report["failures"][0]["species_below_threshold"] == ["beta"]


def test_species_with_too_few_observations_fails_loudly() -> None:
    rows = _species("alpha", 20) + _species("beta", 14, imgs=5)  # 70 images, 14 obs
    res = prepare(rows, CLASSES, LIC, [], SALT)
    assert res.status == "FAILED"
    split_fail = next(f for f in res.report["failures"] if f["step"] == "split")
    assert split_fail["species"][0]["species"] == "beta"
    assert split_fail["species"][0]["reason"] == "obs<15"


def test_exact_dedup_and_label_conflict() -> None:
    rows = _base()
    dup = dict(rows[0], path="images/alpha/zzzz.jpg", original_sha256=_h("other"))
    conflict = dict(rows[3], path="images/beta/conflict.jpg", species_slug="beta")
    res = prepare([*rows, dup, conflict], CLASSES, LIC, [], SALT)
    assert res.ok
    d = res.report["dedup"]["training_pool"]
    assert d["dropped_duplicates"] == 1
    assert d["dropped_label_conflict_rows"] == 2
    assert d["label_conflicts"][0]["species"] == ["alpha", "beta"]
    paths = {r["path"] for r in res.rows}
    assert rows[0]["path"] in paths and "images/alpha/zzzz.jpg" not in paths
    assert rows[3]["path"] not in paths


def test_ood_disjointness() -> None:
    rows = _base()
    ood = dict(rows[0], path="ood/a.jpg", set="ood-v1", sha256=_h("ood"))
    res = prepare([*rows, ood], CLASSES, LIC, [], SALT)
    assert res.ok
    o = res.report["ood_disjointness"]
    assert o["removed_by_original_sha256"] == 1
    assert o["overlap_after_filter"] == 0
    assert o["removed_by_observation_id"] == 2  # the other images of that observation


def test_empty_observation_id_uses_fallback() -> None:
    rows = _base()
    for r in rows[:6]:
        r["observation_id"] = ""
    res = prepare(rows, CLASSES, LIC, [], SALT)
    assert res.ok
    assert res.report["observation_ids"]["empty_in_filtered_set"] == 6


def test_validation_failure() -> None:
    rows = _base()
    rows[0]["width"] = 1024
    rows[1]["sha256"] = "XYZ"
    res = prepare(rows, CLASSES, LIC, [], SALT)
    assert res.status == "FAILED"
    assert set(res.report["validation"]) == {"bad_dimensions", "bad_sha256"}


def test_operator_exclusion() -> None:
    rows = _base() + _species("gamma", 3)
    classes = [*CLASSES, ClassSpec("gamma", False, 40)]
    assert prepare(rows, classes, LIC, [], SALT).status == "FAILED"
    res = prepare(rows, classes, LIC, [], SALT, excluded_species=["gamma"])
    assert res.ok
    assert res.report["operator_excluded"]["rows"] == 9


def test_write_outputs(tmp_path: Path) -> None:
    res = prepare(_base(), CLASSES, LIC, [], SALT)
    written = write_outputs(res, tmp_path)
    assert {p.name for p in written} == {
        "split_report.json",
        "split_report.md",
        "split_manifest.parquet",
        "labels.json",
    }
    import pyarrow.parquet as pq

    assert pq.read_table(tmp_path / "split_manifest.parquet").num_rows == len(res.rows)
    bad = prepare(_species("alpha", 3), CLASSES, LIC, [], SALT)
    write_outputs(bad, tmp_path)
    assert not (tmp_path / "split_manifest.parquet").exists()


def test_repo_class_list_is_67() -> None:
    classes = load_classes(ROOT / "configs" / "pokrycie-67.csv")
    assert len(classes) == 67
    assert {c.threshold for c in classes} <= {40, 55}


def test_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    classes = load_classes(ROOT / "configs" / "pokrycie-67.csv")
    rows = []
    for c in classes:
        rows += _species(c.slug, 20)
    rows += _species("not_in_head", 2)
    manifest = tmp_path / "manifest_768.parquet"
    pq.write_table(pa.Table.from_pylist(rows), manifest)
    ui = tmp_path / "ui.csv"
    ui.write_text("path,species_slug\n" + rows[0]["path"] + ",x\n", encoding="utf-8")
    salt = tmp_path / "salt"
    salt.write_text("cli-salt\n", encoding="utf-8")
    monkeypatch.setenv("GRZYBOBRANIE_SPLIT_SALT_PATH", str(salt))
    out = tmp_path / "out"
    sidecar = tmp_path / "dup.csv"
    sidecar.write_text("path,sha256,dup_group,keep,reason\n", encoding="utf-8")
    cfg = json.loads((ROOT / "configs" / "data.json").read_text(encoding="utf-8"))
    cfg.pop("frozen_split", None)
    cfg_path = tmp_path / "data.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    code = main(
        [
            "--config",
            str(cfg_path),
            "--manifest",
            str(manifest),
            "--ui-exclusions",
            str(ui),
            "--dedup-sidecar",
            str(sidecar),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    report = json.loads((out / "split_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "OK"
    assert report["dedup"]["source"].startswith("sidecar")
    assert report["dedup_sidecar_sha256"]
    assert len(json.loads((out / "labels.json").read_text())["classes"]) == 67
    assert "cli-salt" not in (out / "split_report.json").read_text(encoding="utf-8")


def test_duplicate_photo_unions_distinct_observations() -> None:
    """Two otherwise unrelated observations that share a photo must be one split group."""
    rows = _base()
    a = _row(
        "alpha", 100, 0, author_key="inaturalist:alice", observation_id="inat:obs-a"
    )
    a2 = _row(
        "alpha", 100, 1, author_key="inaturalist:alice", observation_id="inat:obs-a"
    )
    b = _row("alpha", 200, 0, author_key="inaturalist:bob", observation_id="inat:obs-b")
    b2 = _row(
        "alpha", 200, 1, author_key="inaturalist:bob", observation_id="inat:obs-b"
    )
    b["sha256"] = a["sha256"]
    res = prepare([*rows, a, a2, b, b2], CLASSES, LIC, [], SALT)
    assert res.ok
    by = {r["path"]: r for r in res.rows if r["split"] != "ood"}
    assert a["path"] in by and b["path"] not in by
    assert a2["path"] in by and b2["path"] in by
    assert by[a2["path"]]["group_key"] == by[b2["path"]]["group_key"]
    assert by[a2["path"]]["split"] == by[b2["path"]]["split"]
    d = res.report["dedup"]["training_pool"]
    assert d["clusters_linking_distinct_observations"] >= 1
    # Without the union, alice and bob would be two groups: they do not share an author.
    assert by[a["path"]]["group_key"] == by[b2["path"]]["group_key"]


def test_label_conflict_cluster_still_unions_remaining_photos() -> None:
    """Dropping a conflicting pair still groups the remaining photos of both observations."""
    rows = _base()
    a = _row(
        "alpha", 100, 0, author_key="inaturalist:alice", observation_id="inat:obs-a"
    )
    a2 = _row(
        "alpha", 100, 1, author_key="inaturalist:alice", observation_id="inat:obs-a"
    )
    b = _row("beta", 200, 0, author_key="inaturalist:bob", observation_id="inat:obs-b")
    b2 = _row("beta", 200, 1, author_key="inaturalist:bob", observation_id="inat:obs-b")
    b["original_sha256"] = a["original_sha256"]
    res = prepare([*rows, a, a2, b, b2], CLASSES, LIC, [], SALT)
    assert res.ok
    by = {r["path"]: r for r in res.rows if r["split"] != "ood"}
    assert a["path"] not in by and b["path"] not in by
    assert by[a2["path"]]["group_key"] == by[b2["path"]]["group_key"]
    assert by[a2["path"]]["split"] == by[b2["path"]]["split"]


# --- dedup sidecar (data agent, authoritative) --------------------------------------------


def _side(
    path: str, sha: str, group: str, keep: bool, reason: str = "diff_obs"
) -> dict:
    return {
        "path": path,
        "sha256": sha,
        "dup_group": group,
        "keep": keep,
        "reason": reason,
    }


def _dup_pair() -> tuple[list[dict], list[dict]]:
    """Two alpha observations (different authors) that share one photo; 2 images each."""
    a0 = _row("alpha", 100, 0, author_key="inaturalist:alice", observation_id="inat:oa")
    a1 = _row("alpha", 100, 1, author_key="inaturalist:alice", observation_id="inat:oa")
    b0 = _row("alpha", 200, 0, author_key="inaturalist:bob", observation_id="inat:ob")
    b1 = _row("alpha", 200, 1, author_key="inaturalist:bob", observation_id="inat:ob")
    b0["sha256"] = a0["sha256"]
    b0["original_sha256"] = a0["original_sha256"]
    side = [
        _side(a0["path"], a0["sha256"], "D1", True),
        _side(b0["path"], b0["sha256"], "D1", False),
    ]
    return [a0, a1, b0, b1], side


def test_load_dedup_sidecar(tmp_path: Path) -> None:
    f = tmp_path / "d.csv"
    f.write_text(
        "path,sha256,dup_group,keep,reason\nimages/a.jpg,"
        + "a" * 64
        + ",D1,true,same_obs\n"
        "images/b.jpg," + "a" * 64 + ",D1,false,same_obs\n",
        encoding="utf-8",
    )
    rows = load_dedup_sidecar(f)
    assert [r["keep"] for r in rows] == [True, False]
    f.write_text("path,sha256,dup_group,keep,reason\nx," + "a" * 64 + ",D1,maybe,r\n")
    with pytest.raises(ValueError, match="keep"):
        load_dedup_sidecar(f)
    f.write_text("path,sha256\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_dedup_sidecar(f)


def test_sidecar_is_authoritative_and_unions_before_dropping() -> None:
    dups, side = _dup_pair()
    res = prepare([*_base(), *dups], CLASSES, LIC, [], SALT, dedup_sidecar=side)
    assert res.ok, res.report["failures"]
    by = {r["path"]: r for r in res.rows}
    a0, a1, b0, b1 = (d["path"] for d in dups)
    assert a0 in by and b0 not in by  # keep=false dropped
    # alice and bob share no author/observation, only the dropped copy: still ONE group
    assert by[a1]["group_key"] == by[b1]["group_key"]
    assert by[a1]["split"] == by[b1]["split"]
    d = res.report["dedup"]
    assert d["source"].startswith("sidecar")
    assert d["training_pool"]["duplicate_clusters"] == 1
    assert d["training_pool"]["dropped_duplicates"] == 1
    assert d["training_pool"]["clusters_linking_distinct_observations"] == 1
    assert d["training_pool"]["cross_check_own_dedup"]["identical"] is True


def test_without_union_the_two_observations_would_be_separate_groups() -> None:
    """Control: an empty sidecar and no own-cluster means distinct groups (sanity of the test)."""
    dups, _ = _dup_pair()
    for d in dups:
        d["sha256"] = _h("distinct", d["path"])
        d["original_sha256"] = _h("distinct-o", d["path"])
    res = prepare([*_base(), *dups], CLASSES, LIC, [], SALT, dedup_sidecar=[])
    assert res.ok
    by = {r["path"]: r for r in res.rows}
    assert by[dups[1]["path"]]["group_key"] != by[dups[3]["path"]]["group_key"]


def test_sidecar_conflict_group_drops_both_rows() -> None:
    base = _base()
    x = _row("alpha", 300, 0, observation_id="inat:ox")
    y = _row("beta", 301, 0, observation_id="inat:oy")
    y["sha256"] = x["sha256"]
    side = [
        _side(x["path"], x["sha256"], "D9", False, "label_conflict"),
        _side(y["path"], y["sha256"], "D9", False, "label_conflict"),
    ]
    res = prepare([*base, x, y], CLASSES, LIC, [], SALT, dedup_sidecar=side)
    assert res.ok
    paths = {r["path"] for r in res.rows}
    assert x["path"] not in paths and y["path"] not in paths
    t = res.report["dedup"]["training_pool"]
    assert t["dropped_label_conflict_rows"] == 2
    assert t["dropped_duplicates"] == 0
    assert t["label_conflicts"][0]["species"] == ["alpha", "beta"]
    assert t["cross_check_own_dedup"]["identical"] is True


def test_sidecar_vs_own_differences_are_reported_not_fatal() -> None:
    dups, _ = _dup_pair()
    # sidecar knows nothing about the duplicate pair; an unrelated row is dropped instead
    base = _base()
    victim = base[0]
    side = [
        _side(victim["path"], victim["sha256"], "D1", False, "same_obs"),
        _side(base[1]["path"], base[1]["sha256"], "D1", True, "same_obs"),
    ]
    res = prepare([*base, *dups], CLASSES, LIC, [], SALT, dedup_sidecar=side)
    assert res.ok, res.report["failures"]
    cc = res.report["dedup"]["training_pool"]["cross_check_own_dedup"]
    assert cc["identical"] is False
    assert cc["own_would_drop_but_sidecar_keeps"] == 1
    assert cc["sidecar_drops_but_own_keeps"] == 1
    assert cc["groups_only_in_own"] == 1 and cc["groups_only_in_sidecar"] == 1
    paths = {r["path"] for r in res.rows}
    assert victim["path"] not in paths  # sidecar wins
    assert dups[2]["path"] in paths  # sidecar kept the duplicate
    # ...but own clustering still keeps both observations in one group (no leakage)
    by = {r["path"]: r for r in res.rows}
    assert by[dups[1]["path"]]["group_key"] == by[dups[3]["path"]]["group_key"]


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda s, b: s[0].update(path="images/nope.jpg"), "path_not_in_manifest"),
        (lambda s, b: s[0].update(sha256="0" * 64), "sha256_mismatch"),
        (lambda s, b: s[1].update(keep=True), "group_with_multiple_keeps"),
        (lambda s, b: s[0].update(keep=False), "group_without_keep"),
        (
            lambda s, b: [e.update(reason="label_conflict") for e in s],
            "label_conflict_group_with_keep",
        ),
        (lambda s, b: s.append(dict(s[0])), "duplicate_path"),
        (lambda s, b: s.pop(), "group_smaller_than_2"),
    ],
)
def test_invalid_sidecar_fails(mutate, error: str) -> None:
    dups, side = _dup_pair()
    mutate(side, dups)
    res = prepare([*_base(), *dups], CLASSES, LIC, [], SALT, dedup_sidecar=side)
    assert res.status == "FAILED"
    assert res.report["failures"][0]["step"] == "dedup_sidecar"
    assert error in res.report["dedup"]["errors"]


def test_sidecar_species_mismatch_without_conflict_reason_fails() -> None:
    x = _row("alpha", 300, 0)
    y = _row("beta", 301, 0)
    y["sha256"] = x["sha256"]
    side = [
        _side(x["path"], x["sha256"], "D", True),
        _side(y["path"], y["sha256"], "D", False),
    ]
    res = prepare([*_base(), x, y], CLASSES, LIC, [], SALT, dedup_sidecar=side)
    assert res.status == "FAILED"
    assert "species_mismatch_without_conflict_reason" in res.report["dedup"]["errors"]


# --- licence_url refresh: missing URL => training-only -------------------------------------


def test_empty_license_url_is_never_ui_allowed() -> None:
    rows = _base()
    victim = rows[0]  # CC BY, would be UI-allowed
    victim["license_url"] = ""
    res = prepare(rows, CLASSES, LIC, [], SALT)  # no iNaturalist assumption by default
    assert res.ok
    by = {r["path"]: r for r in res.rows}
    assert by[victim["path"]]["license_url_missing"] is True
    assert by[victim["path"]]["ui_allowed"] is False
    assert by[victim["path"]]["license_spdx"] == "LicenseRef-CC-BY-unversioned"
    assert by[rows[1]["path"]]["ui_allowed"] is True
    m = res.report["license_url_missing"]
    assert m["ui_excluded_by_rule"] == 1
    assert m["paths"][0]["path"] == victim["path"]


def test_inaturalist_assumption_is_off_by_default() -> None:
    rows = _base()  # beta: CC BY-NC without URL, source inaturalist
    off = prepare(rows, CLASSES, LIC, [], SALT)
    on = prepare(rows, CLASSES, LIC, [], SALT, assume_inaturalist_cc40=True)
    assert off.report["licenses"]["training_version_unknown"] == 90
    assert (
        off.report["license_assumptions"]["inaturalist_unversioned_cc_as_4.0"][
            "enabled"
        ]
        is False
    )
    assert on.report["licenses"]["training_version_unknown"] == 0
    assert on.report["licenses"]["training_version_assumed_inat_cc40"] == 90


# --------------------------------------------------------------------------- frozen split


def _write_base(tmp_path: Path, res) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    base = tmp_path / "base_split_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(res.rows), base)
    return base


def _frozen_setup(tmp_path: Path):
    base_res = prepare(_base(), CLASSES, LIC, [], SALT)
    assert base_res.ok
    base = _write_base(tmp_path, base_res)
    split_of = {r["path"]: r["split"] for r in base_res.rows}
    return base_res, base, split_of


def _author_with_split(base_res, split: str, species: str = "alpha") -> str:
    for r in base_res.rows:
        if r["split"] == split and r["species_slug"] == species:
            return r["author_key"]
    raise AssertionError(split)


def _obs_with_split(base_res, split: str, species: str = "alpha") -> str:
    for r in base_res.rows:
        if r["split"] == split and r["species_slug"] == species:
            return r["observation_id"]
    raise AssertionError(split)


RULES = {
    "set-train": {"mode": "train"},
    "set-obs": {"mode": "observation"},
    "set-author": {"mode": "author"},
}


def test_frozen_split_keeps_old_rows_and_applies_rules(tmp_path: Path) -> None:
    base_res, base, split_of = _frozen_setup(tmp_path)
    rows = _base()
    # train rule: new author
    rows.append(_row("alpha", 900, set="set-train"))
    # observation rule: extra photo of an existing val observation
    val_obs = _obs_with_split(base_res, "val")
    src = next(r for r in base_res.rows if r["observation_id"] == val_obs)
    rows.append(
        _row(
            "alpha",
            901,
            observation_id=val_obs,
            author_key=src["author_key"],
            set="set-obs",
        )
    )
    # author rule: new observation by an author whose group is in test
    test_author = _author_with_split(base_res, "test")
    rows.append(_row("alpha", 902, author_key=test_author, set="set-author"))
    # reserve species stays out of the split manifest
    rows += _species("reserve_sp", 2, set="set-reserve")

    res = prepare(
        rows, CLASSES, LIC, [], SALT, frozen={"base_manifest": base, "rules": RULES}
    )
    assert res.ok, res.report["failures"]
    new_split = {r["path"]: r["split"] for r in res.rows}
    for p, s in split_of.items():
        assert new_split[p] == s
    assert new_split["images/alpha/0900_0.jpg"] == "train"
    assert new_split["images/alpha/0901_0.jpg"] == "val"
    assert new_split["images/alpha/0902_0.jpg"] == "test"
    assert not any(r["species_slug"] == "reserve_sp" for r in res.rows)
    assert res.labels == base_res.labels
    fz = res.report["frozen_split"]
    assert fz["new_rows"] == 3
    assert fz["new_rows_by_set_and_split"]["set-author"] == {"test": 1}


def _problems(res) -> set[str]:
    assert not res.ok
    return {
        p["problem"]
        for f in res.report["failures"]
        if f["step"] == "frozen_split"
        for p in f["problems"]
    }


def test_frozen_split_new_row_without_rule_fails(tmp_path: Path) -> None:
    _, base, _ = _frozen_setup(tmp_path)
    rows = _base() + [_row("alpha", 900, set="set-unknown")]
    res = prepare(
        rows, CLASSES, LIC, [], SALT, frozen={"base_manifest": base, "rules": RULES}
    )
    assert "new_row_without_rule" in _problems(res)


def test_frozen_split_train_rule_refuses_duplicate_of_val_or_test(
    tmp_path: Path,
) -> None:
    base_res, base, _ = _frozen_setup(tmp_path)
    val_row = next(r for r in base_res.rows if r["split"] == "val")
    dup = _row("alpha", 900, set="set-train", sha256=val_row["sha256"])
    # through prepare(): exact dedup drops the copy before the split, so nothing is placed
    res = prepare(
        _base() + [dup],
        CLASSES,
        LIC,
        [],
        SALT,
        frozen={"base_manifest": base, "rules": RULES},
    )
    assert res.ok, res.report["failures"]
    assert dup["path"] not in {r["path"] for r in res.rows}
    assert res.report["frozen_split"]["new_rows"] == 0
    # directly: a train-rule row still in the pool that shares a sha with val is refused
    kept = [dict(r) for r in base_res.rows if r["split"] != "ood"]
    ood = [dict(r) for r in base_res.rows if r["split"] == "ood"]
    kept.append(dict(dup, group_key="author:new"))
    base_map = {r["path"]: r["split"] for r in base_res.rows}
    with pytest.raises(fs.FrozenSplitError) as exc:
        fs.assign_frozen(kept, ood, base_map, RULES)
    assert "train_rule_row_in_dedup_cluster_with_val_or_test" in {
        p["problem"] for p in exc.value.problems
    }


def test_frozen_split_observation_rule_refuses_unknown_observation(
    tmp_path: Path,
) -> None:
    _, base, _ = _frozen_setup(tmp_path)
    rows = _base() + [_row("alpha", 900, set="set-obs")]
    res = prepare(
        rows, CLASSES, LIC, [], SALT, frozen={"base_manifest": base, "rules": RULES}
    )
    assert "observation_not_in_base" in _problems(res)


def test_frozen_split_author_rule_refuses_unseen_author(tmp_path: Path) -> None:
    _, base, _ = _frozen_setup(tmp_path)
    rows = _base() + [_row("alpha", 900, set="set-author")]
    res = prepare(
        rows, CLASSES, LIC, [], SALT, frozen={"base_manifest": base, "rules": RULES}
    )
    assert "author_group_not_in_base" in _problems(res)


def test_frozen_split_author_rule_fails_when_author_would_span_splits(
    tmp_path: Path,
) -> None:
    base_res, base, _ = _frozen_setup(tmp_path)
    # a train-rule row by an author whose existing group is in val leaks across splits
    val_author = _author_with_split(base_res, "val")
    rows = _base() + [_row("alpha", 900, author_key=val_author, set="set-train")]
    res = prepare(
        rows, CLASSES, LIC, [], SALT, frozen={"base_manifest": base, "rules": RULES}
    )
    probs = _problems(res)
    assert "author_key_spans_splits" in probs and "group_key_spans_splits" in probs


def test_frozen_split_detects_missing_base_rows_and_wrong_sha(tmp_path: Path) -> None:
    _, base, _ = _frozen_setup(tmp_path)
    fewer = [r for r in _base() if r["path"] != "images/alpha/0000_0.jpg"]
    res = prepare(
        fewer, CLASSES, LIC, [], SALT, frozen={"base_manifest": base, "rules": RULES}
    )
    assert "base_rows_missing_from_pool" in _problems(res)
    res = prepare(
        _base(),
        CLASSES,
        LIC,
        [],
        SALT,
        frozen={
            "base_manifest": base,
            "base_manifest_sha256": "0" * 64,
            "rules": RULES,
        },
    )
    assert "base_manifest_sha256_mismatch" in _problems(res)


def test_repo_config_frozen_rules() -> None:
    cfg = json.loads((ROOT / "configs" / "data.json").read_text(encoding="utf-8"))
    fz = cfg["frozen_split"]
    assert fz["base_revision"] == "bf2b19c4f44ac62cd8ccfd0172665c217a6ac420"
    assert fz["rules"]["species-deadly-20261215"]["mode"] == "author"
    assert fz["rules"]["species-deadly-sameobs-20261215"]["mode"] == "observation"
    assert len(fz["base_manifest_sha256"]) == 64


def test_repo_committed_frozen_base_is_salt_free_and_matches_config() -> None:
    import hashlib

    import pyarrow.parquet as pq

    cfg = json.loads((ROOT / "configs" / "data.json").read_text(encoding="utf-8"))
    fz = cfg["frozen_split"]
    base = ROOT / fz["base_manifest"]
    assert base.is_file(), (
        "the frozen base must be committed so a fresh clone can rebuild"
    )
    assert not fz["base_manifest"].startswith("data/")
    assert hashlib.sha256(base.read_bytes()).hexdigest() == fz["base_manifest_sha256"]
    table = pq.read_table(base)
    assert table.schema.names == ["path", "original_sha256", "split"]
    assert table.num_rows == 91449
    counts = {}
    for s_ in table["split"].to_pylist():
        counts[s_] = counts.get(s_, 0) + 1
    assert counts == {"train": 60602, "val": 13082, "test": 13314, "ood": 4451}
    loaded = fs.load_base_assignment(base, fz["base_manifest_sha256"])
    assert len(loaded) == 91449
