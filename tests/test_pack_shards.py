import hashlib
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from grzybobranie_ml import pack_shards as ps

HF_REV = "2" * 40
LABELS = ["amanita_a", "boletus_b", "cantharellus_c"]


def _jpeg(seed: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16 + seed % 5, 12), (seed * 7 % 256, seed * 13 % 256, 90)).save(
        buf, format="JPEG", quality=85
    )
    return buf.getvalue()


def _build(
    tmp_path: Path, per_class: int = 8, *, extra: list[dict] | None = None
) -> tuple[Path, Path, list[dict]]:
    """Fake dataset dir + split manifest + labels.json. Returns (splits_dir, images_dir, rows)."""
    images = tmp_path / "hf"
    splits = tmp_path / "splits"
    splits.mkdir()
    rows: list[dict] = []
    n = 0
    split_cycle = ["train", "train", "train", "train", "val", "test", "train", "val"]
    for ci, slug in enumerate(LABELS):
        for i in range(per_class):
            n += 1
            data = _jpeg(n)
            rel = f"images/{slug}/{n:05d}.jpg"
            (images / rel).parent.mkdir(parents=True, exist_ok=True)
            (images / rel).write_bytes(data)
            rows.append(
                {
                    "path": rel,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "original_sha256": hashlib.sha256(b"orig%d" % n).hexdigest(),
                    "species_slug": slug,
                    "class_index": ci,
                    "split": split_cycle[i % len(split_cycle)],
                    "set": "species-65-20261117",
                    "observation_id": "" if n % 5 == 0 else f"inat:{n}",
                    "license": "CC BY",
                    "license_spdx": "CC-BY-4.0",
                    "author_key": f"inaturalist:u{n}",
                }
            )
    rows += extra or []
    pq.write_table(pa.Table.from_pylist(rows), splits / "split_manifest.parquet")
    (splits / "labels.json").write_text(
        json.dumps({"source": "configs/pokrycie-67.csv", "classes": LABELS}),
        encoding="utf-8",
    )
    return splits, images, rows


def _run(splits: Path, images: Path, out: Path, **kw):
    return ps.pack(splits, images, out, hf_repo="lonwi/x", hf_revision=HF_REV, **kw)


def _read_samples(shard_dir: Path) -> list[tuple[str, dict[str, bytes]]]:
    out: list[tuple[str, dict[str, bytes]]] = []
    for tar_path in sorted(shard_dir.glob("*.tar")):
        cur: dict[str, dict[str, bytes]] = defaultdict(dict)
        order: list[str] = []
        with tarfile.open(tar_path) as tf:
            for m in tf:
                key, ext = m.name.rsplit(".", 1)
                if key not in cur:
                    order.append(key)
                cur[key][ext] = tf.extractfile(m).read()
        out += [(k, cur[k]) for k in order]
    return out


def test_pack_contents_and_contract(tmp_path: Path) -> None:
    splits, images, rows = _build(tmp_path)
    res = _run(splits, images, tmp_path / "out")
    assert res.ok, res.errors
    by_key = {r["original_sha256"]: r for r in rows}
    seen = set()
    for split in ("train", "val", "test"):
        samples = _read_samples(tmp_path / "out" / split)
        for key, members in samples:
            r = by_key[key]
            assert r["split"] == split
            assert set(members) == {"cls", "jpg", "json"}
            assert (
                members["jpg"] == (images / r["path"]).read_bytes()
            )  # bytes unchanged
            assert hashlib.sha256(members["jpg"]).hexdigest() == r["sha256"]
            assert members["cls"] == str(LABELS.index(r["species_slug"])).encode(
                "ascii"
            )
            meta = json.loads(members["json"])
            assert meta["species_slug"] == r["species_slug"]
            assert meta["class_index"] == r["class_index"]
            assert meta["observation_id"] == r["observation_id"]
            assert meta["license"] == {"raw": "CC BY", "spdx": "CC-BY-4.0"}
            assert meta["set"] == "species-65-20261117"
            assert meta["original_sha256"] == key and meta["sha256"] == r["sha256"]
            assert "author_key" not in meta and "anon" not in members["json"].decode()
            seen.add(key)
    assert seen == set(by_key)
    totals = res.index["totals"]
    assert sum(t["samples"] for t in totals.values()) == len(rows)
    assert res.index["labels"] == LABELS
    assert res.index["seed"] == ps.DEFAULT_SEED
    train_counts = totals["train"]["class_counts"]
    assert train_counts == [
        sum(1 for r in rows if r["split"] == "train" and r["class_index"] == c)
        for c in range(3)
    ]


def test_tar_headers_and_member_order_are_fixed(tmp_path: Path) -> None:
    splits, images, _ = _build(tmp_path)
    assert _run(splits, images, tmp_path / "out").ok
    tar_path = next((tmp_path / "out" / "train").glob("*.tar"))
    with tarfile.open(tar_path) as tf:
        members = tf.getmembers()
    assert all(
        m.mtime == 0 and m.uid == 0 and m.gid == 0 and m.mode == 0o644 for m in members
    )
    assert all(m.uname == "" and m.gname == "" and m.isreg() for m in members)
    exts = [m.name.rsplit(".", 1)[1] for m in members]
    assert exts == ["cls", "jpg", "json"] * (len(members) // 3)
    keys = [m.name.rsplit(".", 1)[0] for m in members]
    assert all(keys[i] == keys[i + 1] == keys[i + 2] for i in range(0, len(keys), 3))
    assert all(len(k) == 64 and "." not in k for k in keys)


def test_rerun_is_byte_identical(tmp_path: Path) -> None:
    splits, images, _ = _build(tmp_path)
    a = _run(
        splits, images, tmp_path / "a", train_shard_bytes=4096, eval_shard_bytes=2048
    )
    b = _run(
        splits, images, tmp_path / "b", train_shard_bytes=4096, eval_shard_bytes=2048
    )
    assert a.ok and b.ok
    files_a = sorted(
        p.relative_to(tmp_path / "a")
        for p in (tmp_path / "a").rglob("*")
        if p.is_file()
    )
    files_b = sorted(
        p.relative_to(tmp_path / "b")
        for p in (tmp_path / "b").rglob("*")
        if p.is_file()
    )
    assert files_a == files_b and any(str(f).endswith(".tar") for f in files_a)
    for f in files_a:
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes(), f
    assert a.index == b.index


def test_seed_changes_order_not_content(tmp_path: Path) -> None:
    splits, images, _ = _build(tmp_path)
    assert _run(splits, images, tmp_path / "a", seed=1).ok
    assert _run(splits, images, tmp_path / "b", seed=2).ok
    ka = [k for k, _ in _read_samples(tmp_path / "a" / "train")]
    kb = [k for k, _ in _read_samples(tmp_path / "b" / "train")]
    assert ka != kb and sorted(ka) == sorted(kb)
    # plan_order itself: sorted then shuffled, reproducible
    s = [ps.Sample(f"{i:064x}", "p", "s", 0, {}) for i in range(30)]
    assert [x.key for x in ps.plan_order(s, 7, "train")] == [
        x.key for x in ps.plan_order(s[::-1], 7, "train")
    ]
    assert [x.key for x in ps.plan_order(s, 7, "train")] != [
        x.key for x in ps.plan_order(s, 7, "val")
    ]


def test_shards_roll_over_and_index_matches_files(tmp_path: Path) -> None:
    splits, images, rows = _build(tmp_path, per_class=12)
    out = tmp_path / "out"
    res = _run(splits, images, out, train_shard_bytes=6000, eval_shard_bytes=3000)
    assert res.ok
    shards = res.index["shards"]
    assert len({s["split"] for s in shards}) == 3
    train = [s for s in shards if s["split"] == "train"]
    assert len(train) > 1 and [s["name"] for s in train] == [
        f"train-{i:06d}.tar" for i in range(len(train))
    ]
    for s in shards:
        path = out / s["split"] / s["name"]
        assert path.stat().st_size == s["bytes"]
        assert ps.sha256_file(path) == s["sha256"]
        assert sum(s["class_counts"]) == s["samples"] > 0
    sums = (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert f"{ps.sha256_file(out / 'shards.json')}  shards.json" in sums
    for s in shards:
        assert f"{s['sha256']}  {s['split']}/{s['name']}" in sums
    idx = json.loads((out / "shards.json").read_text(encoding="utf-8"))
    assert idx["hf_revision"] == HF_REV
    assert idx["split_manifest_sha256"] == ps.sha256_file(
        splits / "split_manifest.parquet"
    )
    assert idx["labels_sha256"] == ps.sha256_file(splits / "labels.json")
    assert sum(t["samples"] for t in idx["totals"].values()) == len(rows)


def test_sha256_mismatch_and_missing_files_publish_nothing(tmp_path: Path) -> None:
    splits, images, rows = _build(tmp_path)
    (images / rows[0]["path"]).write_bytes(b"corrupted")
    (images / rows[5]["path"]).unlink()
    out = tmp_path / "out"
    res = _run(splits, images, out)
    assert not res.ok
    assert res.errors["sha256_mismatch"] == [rows[0]["path"]]
    assert res.errors["missing_image"] == [rows[5]["path"]]
    assert not out.exists() or not any(out.rglob("*.tar"))
    assert not (out / ".staging").exists()
    assert not (out / "shards.json").exists()


def test_refuses_windows_mount_and_existing_output(tmp_path: Path) -> None:
    assert ps.is_windows_mount("/mnt/c/Users/x/shards")
    assert ps.is_windows_mount("/mnt/d")
    assert not ps.is_windows_mount(tmp_path)
    splits, images, _ = _build(tmp_path)
    with pytest.raises(ps.PackError, match="/mnt"):
        _run(splits, images, Path("/mnt/c/shards-test"))
    out = tmp_path / "out"
    assert _run(splits, images, out).ok
    with pytest.raises(ps.PackError, match="already exists"):
        _run(splits, images, out)
    assert _run(splits, images, out, overwrite=True).ok


def test_ood_rows_are_not_packed_and_are_counted(tmp_path: Path) -> None:
    extra = [
        {
            "path": "images/ood/1.jpg",
            "sha256": "a" * 64,
            "original_sha256": "b" * 64,
            "species_slug": "",
            "class_index": None,
            "split": "ood",
            "set": "ood-v1",
            "observation_id": "x",
            "license": "CC BY",
            "license_spdx": "CC-BY-4.0",
            "author_key": "a",
        }
    ]
    splits, images, rows = _build(tmp_path, extra=extra)
    res = _run(splits, images, tmp_path / "out")
    assert res.ok
    assert res.index["rows_skipped_by_split"] == {"ood": 1}
    assert sum(t["samples"] for t in res.index["totals"].values()) == len(rows) - 1


def test_label_and_key_inconsistencies_fail(tmp_path: Path) -> None:
    splits, images, rows = _build(tmp_path)
    bad = [dict(r) for r in rows]
    bad[0]["class_index"] = 2  # wrong index for amanita_a
    bad[1]["original_sha256"] = bad[2]["original_sha256"]  # duplicate key
    bad[3]["species_slug"] = "not_a_label"
    pq.write_table(pa.Table.from_pylist(bad), splits / "split_manifest.parquet")
    res = _run(splits, images, tmp_path / "out")
    assert not res.ok
    assert {"class_index_mismatch", "duplicate_key", "species_not_in_labels"} <= set(
        res.errors
    )
    assert not (tmp_path / "out" / "shards.json").exists()


def test_labels_must_be_alphabetical_and_report_must_match_revision(
    tmp_path: Path,
) -> None:
    splits, images, _ = _build(tmp_path)
    (splits / "labels.json").write_text(
        json.dumps({"classes": ["boletus_b", "amanita_a", "cantharellus_c"]}),
        encoding="utf-8",
    )
    with pytest.raises(ps.PackError, match="alphabetical"):
        _run(splits, images, tmp_path / "o1")
    (splits / "labels.json").write_text(
        json.dumps({"classes": LABELS}), encoding="utf-8"
    )
    (splits / "split_report.json").write_text(
        json.dumps(
            {"status": "OK", "hf_revision": "f" * 40, "salt_fingerprint": "abc"}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ps.PackError, match="HF revision"):
        _run(splits, images, tmp_path / "o2")
    (splits / "split_report.json").write_text(
        json.dumps({"status": "FAILED", "hf_revision": HF_REV}), encoding="utf-8"
    )
    with pytest.raises(ps.PackError, match="status"):
        _run(splits, images, tmp_path / "o3")
    (splits / "split_report.json").write_text(
        json.dumps(
            {"status": "OK", "hf_revision": HF_REV, "salt_fingerprint": "abc123"}
        ),
        encoding="utf-8",
    )
    res = _run(splits, images, tmp_path / "o4")
    assert res.ok and res.index["split_salt_fingerprint"] == "abc123"


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    splits, images, _ = _build(tmp_path)
    cfg = tmp_path / "data.json"
    cfg.write_text(
        json.dumps({"hf_dataset_repo": "lonwi/x", "hf_dataset_revision": HF_REV}),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    argv = [
        "--config", str(cfg), "--splits-dir", str(splits), "--images-dir", str(images),
        "--out", str(out), "--seed", "5",
    ]  # fmt: skip
    assert ps.main(argv) == 0
    assert "train:" in capsys.readouterr().out
    assert json.loads((out / "shards.json").read_text(encoding="utf-8"))["seed"] == 5
    assert ps.main(argv) == 2  # refuses to overwrite
    (images / next(iter(images.rglob("*.jpg"))).relative_to(images)).write_bytes(b"x")
    assert ps.main([*argv, "--overwrite"]) == 2  # sha mismatch
    cfg.write_text(
        json.dumps({"hf_dataset_repo": "x", "hf_dataset_revision": "main"}),
        encoding="utf-8",
    )
    assert ps.main(argv) == 2
