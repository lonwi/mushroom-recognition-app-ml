from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from grzybobranie_ml import class_merge as cm
from grzybobranie_ml import evaluate as ev
from grzybobranie_ml import oe as oe_mod
from grzybobranie_ml import train as tr
from grzybobranie_ml import train_data as td


def test_build_class_merge_basic_and_counts():
    base = ["agaricus_campestris", "amanita_verna", "amanita_virosa", "boletus_edulis"]
    plan = cm.build_class_merge(base, {"amanita_verna_virosa": ["amanita_verna", "amanita_virosa"]})
    assert plan is not None
    assert plan.num_classes == 3
    assert plan.merged_labels == (
        "agaricus_campestris",
        "amanita_verna_virosa",
        "boletus_edulis",
    )
    assert plan.index_map == (0, 1, 1, 2)
    assert plan.remap_counts([100, 10, 40, 200]) == [100, 50, 200]
    arr = plan.remap_array(np.array([0, 1, 2, 3]))
    assert arr.tolist() == [0, 1, 1, 2]
    w = td.class_weights(plan.remap_counts([100, 10, 40, 200]), power=0.5)
    assert len(w) == 3
    assert w[1] > w[0] > w[2]


def test_class_merge_validation_errors():
    base = ["a", "b", "c"]
    with pytest.raises(cm.ClassMergeError):
        cm.build_class_merge(base, {"Bad-Slug": ["a", "b"]})
    with pytest.raises(cm.ClassMergeError):
        cm.build_class_merge(base, {"ab": ["a"]})
    with pytest.raises(cm.ClassMergeError):
        cm.build_class_merge(base, {"ab": ["a", "a"]})
    with pytest.raises(cm.ClassMergeError):
        cm.build_class_merge(base, {"ab": ["a", "unknown"]})
    with pytest.raises(cm.ClassMergeError):
        cm.build_class_merge(base, {"c": ["a", "b"]})
    with pytest.raises(cm.ClassMergeError):
        cm.build_class_merge(base, {"ab": ["a", "b"], "bc": ["b", "c"]})


def test_remap_metadata_safety_precedence_and_dedup():
    base = ["agaricus_campestris", "amanita_verna", "amanita_virosa", "boletus_edulis"]
    plan = cm.build_class_merge(base, {"amanita_verna_virosa": ["amanita_verna", "amanita_virosa"]})
    assert plan is not None

    hs = plan.remap_high_stakes(["amanita_verna", "amanita_virosa"])
    assert hs == ["amanita_verna_virosa"]

    toxic, edible, pairs = plan.remap_toxic_edible_pairs(
        {"amanita_verna", "amanita_virosa"},
        {"agaricus_campestris", "boletus_edulis"},
        [
            ("amanita_verna", "agaricus_campestris"),
            ("amanita_virosa", "agaricus_campestris"),
            ("amanita_verna", "amanita_virosa"),
        ],
    )
    assert toxic == {"amanita_verna_virosa"}
    assert edible == {"agaricus_campestris", "boletus_edulis"}
    assert pairs == [("amanita_verna_virosa", "agaricus_campestris")]

    eval_pairs, status = plan.remap_eval_pairs(
        [
            {"pair": ["amanita_verna", "agaricus_campestris"], "group": "g1"},
            {"pair": ["amanita_virosa", "agaricus_campestris"], "group": "g1"},
            {"pair": ["amanita_verna", "amanita_virosa"], "group": "self"},
        ],
        {
            "amanita_verna": "trujący",
            "amanita_virosa": "śmiertelny",
            "agaricus_campestris": "jadalny",
        },
    )
    assert status["amanita_verna_virosa"] == "śmiertelny"
    assert len(eval_pairs) == 1
    assert eval_pairs[0]["pair"] == ["amanita_verna_virosa", "agaricus_campestris"]


def test_existing_67_class_config_hashes_preserved():
    expected = {
        "configs/train_baseline.json": "5ea869bd6cc1",
        "configs/train_effv2s_256.json": "282afeb8a554",
        "configs/train_effv2s_256_oe.json": "9ce38e62f5dd",
    }
    for path_str, h in expected.items():
        cfg = tr.load_config(Path(path_str))
        assert tr.config_hash(cfg) == h
        assert int(cfg['data']['num_classes']) == 67

    cfg66 = tr.load_config(Path('configs/train_effv2s_256_66cls_mixed_oe.json'))
    assert int(cfg66['data']['num_classes']) == 66
    assert cfg66["data"]["class_merge"] == {
        "amanita_verna_virosa": ["amanita_verna", "amanita_virosa"]
    }


def test_real_karty_and_pokrycie_remap():
    toxic, edible, pairs = oe_mod.toxic_edible_from_pairs_json(Path("configs/karty_sobowtory.json"))
    hs = ev.load_high_stakes(Path("configs/pokrycie-67.csv"))
    base = sorted(toxic | edible | set(hs) | {"amanita_verna", "amanita_virosa"})
    plan = cm.build_class_merge(base, {"amanita_verna_virosa": ["amanita_verna", "amanita_virosa"]})
    assert plan is not None
    hs_m = plan.remap_high_stakes(hs)
    assert "amanita_verna_virosa" in hs_m
    assert "amanita_verna" not in hs_m
    assert "amanita_virosa" not in hs_m
    t_m, e_m, p_m = plan.remap_toxic_edible_pairs(toxic, edible, pairs)
    assert "amanita_verna_virosa" in t_m
    assert "amanita_verna_virosa" not in e_m
    assert len(p_m) == len({frozenset(p) for p in p_m})


def _make_mini_shards(root: Path, labels: list[str]) -> tuple[Path, Path]:
    shards_dir = root / "shards"
    labels_path = root / "labels.json"
    labels_path.write_text(json.dumps({"classes": labels}), encoding="utf-8")
    labels_sha = td._sha256(labels_path)
    entries = []
    for split in ("train", "val"):
        sdir = shards_dir / split
        sdir.mkdir(parents=True, exist_ok=True)
        tar_path = sdir / f"{split}-000000.tar"
        counts = [0] * len(labels)
        with tarfile.open(tar_path, "w") as tf:
            for i in range(len(labels) * 2):
                cls = i % len(labels)
                counts[cls] += 1
                key = f"{split}_{i:04d}"
                img = Image.new('RGB', (32, 32), color=(cls * 50 % 255, 100, 150))
                buf = io.BytesIO()
                img.save(buf, format="JPEG")
                jpg = buf.getvalue()
                for ext, data in (
                    ("jpg", jpg),
                    ("cls", str(cls).encode()),
                    ("json", json.dumps({"class_index": cls, "observation_id": f"obs_{i}"}).encode()),
                ):
                    ti = tarfile.TarInfo(f'{key}.{ext}')
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
        entries.append(
            {
                "split": split,
                "name": tar_path.name,
                "bytes": tar_path.stat().st_size,
                "sha256": td._sha256(tar_path),
                "samples": sum(counts),
                "class_counts": counts,
            }
        )
    (shards_dir / "shards.json").write_text(
        json.dumps(
            {
                "labels": labels,
                "labels_sha256": labels_sha,
                "shards": entries,
            }
        ),
        encoding="utf-8",
    )
    return shards_dir, labels_path


def test_train_and_eval_with_class_merge_smoke(tmp_path: Path):
    base_labels = ["agaricus_campestris", "amanita_verna", "amanita_virosa", "boletus_edulis"]
    shards_dir, labels_path = _make_mini_shards(tmp_path, base_labels)
    cfg = tr.load_config(Path('configs/train_baseline.json'))
    cfg["data"]["shards_dir"] = str(shards_dir)
    cfg["data"]["labels"] = str(labels_path)
    cfg["data"]["num_classes"] = 3
    cfg["data"]["class_merge"] = {"amanita_verna_virosa": ["amanita_verna", "amanita_virosa"]}
    cfg["data"]["image_size"] = 32
    cfg["data"]["num_workers"] = 0
    cfg["model"]["name"] = "tiny_test_cnn"
    cfg["model"]["pretrained"] = False
    cfg["train"]["epochs"] = 2
    cfg["train"]["batch_size"] = 4
    cfg["train"]["amp"] = "off"
    cfg["train"]["ckpt_every_steps"] = 2
    cfg["train"]["log_every_steps"] = 1
    cfg["ema"]["enabled"] = False
    tr.validate_config(cfg)

    run_dir = tmp_path / "run_66_smoke"
    tr.train(cfg, run_dir, device=torch.device("cpu"))
    ck = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    assert ck["meta"]["labels"] == ["agaricus_campestris", "amanita_verna_virosa", "boletus_edulis"]
    assert ck["meta"]["num_classes"] == 3

    metrics = ev.evaluate_run(run_dir, splits=("val",), device=torch.device("cpu"), num_workers=0)
    assert metrics["labels"] == ["agaricus_campestris", "amanita_verna_virosa", "boletus_edulis"]
    assert len(metrics["splits"]["val"]["confusion"]) == 3

