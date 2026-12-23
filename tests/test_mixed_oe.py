from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pytest
from PIL import Image

from grzybobranie_ml import build_mixed_oe as bmo
from grzybobranie_ml import oe as oe_mod


def test_is_allowed_oe_license_strict_vs_reserve():
    assert oe_mod.is_allowed_oe_license("CC0")
    assert not oe_mod.is_allowed_oe_license("CC BY")
    assert not oe_mod.is_allowed_oe_license("CC BY-NC")

    for ok_lic in ("CC0", "CC BY", "CC BY-SA", "CC BY-NC", "pd-self"):
        assert oe_mod.is_allowed_oe_license(ok_lic, allow_hf_reserve_licenses=True)
    for bad_lic in ("CC BY-ND", "CC BY-NC-ND", "ARR", "All Rights Reserved", "unknown"):
        assert not oe_mod.is_allowed_oe_license(bad_lic, allow_hf_reserve_licenses=True)


def test_filter_fungal_oe_rows_rejects_leaks_and_forbidden():
    split_rows = [
        {
            "path": "images/train/a.jpg",
            "split": "train",
            "species_slug": "boletus_edulis",
            "sha256": "sha_train",
            "original_sha256": "orig_train",
            "observation_id": "obs_train",
            "author_key": "inat:train_author",
        },
        {
            "path": "images/val/b.jpg",
            "split": "val",
            "species_slug": "boletus_edulis",
            "sha256": "sha_val",
            "original_sha256": "orig_val",
            "observation_id": "obs_val",
            "author_key": "inat:val_author",
        },
        {
            "path": "images/test/c.jpg",
            "split": "test",
            "species_slug": "boletus_edulis",
            "sha256": "sha_test",
            "original_sha256": "orig_test",
            "observation_id": "obs_test",
            "author_key": "inat:test_author",
        },
        {
            "path": "images/ood/d.jpg",
            "split": "ood",
            "species_slug": "ood_fungus",
            "sha256": "sha_ood",
            "original_sha256": "orig_ood",
            "observation_id": "obs_ood",
            "author_key": "inat:ood_author",
        },
    ]
    hf_rows = [
        {"path": "images/val/b.jpg", "author": "Val Person", "author_key": "inat:val_author", "photo_id": "p_val"},
        {"path": "images/test/c.jpg", "author": "Test Person", "author_key": "inat:test_author", "photo_id": "p_test"},
    ]
    excl = bmo._collect_exclusions(split_rows, hf_rows, in_dist_slugs=["boletus_edulis"])

    def row(idx: int, **kw: str) -> dict[str, str]:
        base = {
            "species_slug": "reserve_sp_1",
            "path": f"images/species-65/reserve_sp_1/{idx}.jpg",
            "sha256": f"sha_{idx}",
            "original_sha256": f"orig_{idx}",
            "observation_id": f"obs_{idx}",
            "photo_id": f"pid_{idx}",
            "author_key": f"inat:ok_{idx}",
            "author": f"OK Author {idx}",
            "license": "CC BY-NC",
            "license_url": "",
            "source": "inaturalist",
            "image_url": "",
            "source_url": "",
        }
        base.update(kw)
        return base

    fungal_rows = [
        row(1),  # clean
        row(2, author_key="inat:val_author"),  # val author_key leak
        row(3, author="test person"),  # test normalized author leak
        row(4, author_key="inat:ood_author"),  # ood author_key leak
        row(5, original_sha256="orig_val"),  # sha leak
        row(6, observation_id="obs_test"),  # obs leak
        row(7, species_slug="boletus_edulis"),  # in-dist species
        row(8, species_slug="ood_fungus"),  # ood species
        row(9, license="CC BY-ND"),  # forbidden ND
        row(10, original_sha256="orig_1"),  # duplicate of row 1
        row(11, author_key="inat:train_author"),  # train-only author is OK
    ]
    kept, stats = bmo.filter_fungal_oe_rows(fungal_rows, excl)
    assert [r['photo_id'] for r in kept] == ['pid_1', 'pid_11']
    assert stats['dropped']['total_dropped'] == 9
    assert stats['retained_rows'] == 2


def test_compute_oe_sample_weights_balanced():
    rows = [
        {"is_fungi": "true", "species_slug": "sp_a"},
        {"is_fungi": "true", "species_slug": "sp_a"},
        {"is_fungi": "true", "species_slug": "sp_a"},
        {"is_fungi": "true", "species_slug": "sp_b"},
        {"is_fungi": "false", "category": "moss"},
        {"is_fungi": "false", "category": "fern"},
    ]
    w = oe_mod.compute_oe_sample_weights(rows, fungal_fraction=0.75, balance_fungal_species=True)
    assert sum(w[:4]) == pytest.approx(0.75)
    assert sum(w[4:]) == pytest.approx(0.25)
    # sp_a (3 items) and sp_b (1 item) should have equal total probability mass
    assert sum(w[:3]) == pytest.approx(w[3])
    assert w[4] == pytest.approx(w[5])

    # Non-fungi-only manifest -> uniform
    w_nf = oe_mod.compute_oe_sample_weights(rows[4:], fungal_fraction=0.75)
    assert w_nf == pytest.approx([0.5, 0.5])


def test_dual_root_oe_dataset_and_check_manifest(tmp_path: Path):
    root_f = tmp_path / "fungal_root"
    root_n = tmp_path / "nonfungi_root"
    (root_f / "sp1").mkdir(parents=True)
    (root_n / "moss").mkdir(parents=True)

    def save_img(p: Path, color: tuple[int, int, int]) -> str:
        Image.new("RGB", (16, 16), color=color).save(p, format="JPEG")
        return hashlib.sha256(p.read_bytes()).hexdigest()

    sha_f = save_img(root_f / "sp1" / "f1.jpg", (10, 20, 30))
    sha_n = save_img(root_n / "moss" / "n1.jpg", (40, 50, 60))

    manifest = tmp_path / "oe_manifest.csv"
    rows = [
        {
            "photo_id": "pf1",
            "observation_id": "of1",
            "sha256": sha_f,
            "original_sha256": "orig_f1",
            "image_url": "",
            "source_url": "",
            "author": "A1",
            "author_key": "inat:a1",
            "license": "CC BY-NC",
            "license_url": "",
            "category": "sp1",
            "oe_source": "fungal_reserve_69",
            "is_fungi": "true",
            "image_root": str(root_f),
            "local_path": "sp1/f1.jpg",
        },
        {
            "photo_id": "pn1",
            "observation_id": "on1",
            "sha256": sha_n,
            "original_sha256": "orig_n1",
            "image_url": "",
            "source_url": "",
            "author": "A2",
            "author_key": "commons:a2",
            "license": "CC0",
            "license_url": "",
            "category": "moss",
            "oe_source": "nonfungi_cc0_v2",
            "is_fungi": "false",
            "image_root": str(root_n),
            "local_path": "moss/n1.jpg",
        },
    ]
    with open(manifest, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Strict CC0 check rejects CC BY-NC
    rep_strict = oe_mod.check_oe_manifest(manifest, tmp_path, [], verify_files=True)
    assert not rep_strict["ok"]

    # Opt-in HF reserve check passes with dual roots
    rep_ok = oe_mod.check_oe_manifest(
        manifest, tmp_path, [], verify_files=True, allow_hf_reserve_licenses=True
    )
    assert rep_ok["ok"]

    # Author leak in val split is caught by check_oe_manifest
    rep_leak = oe_mod.check_oe_manifest(
        manifest,
        tmp_path,
        [{"split": "val", "author_key": "inat:a1"}],
        verify_files=False,
        allow_hf_reserve_licenses=True,
    )
    assert not rep_leak["ok"]

    # OEImageDataset loads both roots cleanly
    ds = oe_mod.OEImageDataset(rows, tmp_path, lambda im, rng: im.size)
    assert len(ds) == 2
    assert ds[0] == (16, 16)
    assert ds[1] == (16, 16)

