import hashlib
import json
from pathlib import Path

import pytest

from grzybobranie_ml.licenses import LicenseMap
from grzybobranie_ml.prepare_data import (
    ClassSpec,
    load_classes,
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
    r1 = prepare(rows, CLASSES, LIC, [], SALT)
    r2 = prepare(list(reversed(rows)), CLASSES, LIC, [], SALT)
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
    code = main(
        ["--manifest", str(manifest), "--ui-exclusions", str(ui), "--out", str(out)]
    )
    assert code == 0
    report = json.loads((out / "split_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "OK"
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
