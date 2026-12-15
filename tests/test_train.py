import hashlib
import io
import json
import random
from pathlib import Path

import jsonschema
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from grzybobranie_ml import evaluate as ev
from grzybobranie_ml import pack_shards as ps
from grzybobranie_ml import train as tr
from grzybobranie_ml import train_data as td
from grzybobranie_ml import train_metrics as tm

REPO = Path(__file__).resolve().parents[1]
HF_REV = json.loads((REPO / "configs/data.json").read_text(encoding="utf-8"))[
    "hf_dataset_revision"
]
LABELS = ["amanita_a", "boletus_b", "cantharellus_c"]


def _jpeg(seed: int, cls: int) -> bytes:
    rng = np.random.default_rng(seed)
    base = np.zeros((30, 40, 3), np.uint8)
    base[..., cls] = 200  # class signal in one channel, so a tiny CNN can learn it
    noise = rng.integers(0, 40, size=base.shape, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(base + noise).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture
def shards(tmp_path: Path) -> Path:
    images = tmp_path / "hf"
    splits = tmp_path / "splits"
    splits.mkdir()
    rows = []
    n = 0
    cycle = ["train"] * 6 + ["val", "val", "test", "test"]
    for ci, slug in enumerate(LABELS):
        for i in range(10 + 4 * ci):  # imbalanced on purpose
            n += 1
            data = _jpeg(n, ci)
            rel = f"images/{slug}/{n:05d}.jpg"
            (images / rel).parent.mkdir(parents=True, exist_ok=True)
            (images / rel).write_bytes(data)
            rows.append(
                {
                    "path": rel,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "original_sha256": hashlib.sha256(b"o%d" % n).hexdigest(),
                    "species_slug": slug,
                    "class_index": ci,
                    "split": cycle[i % len(cycle)],
                    "set": "species-65-20261117",
                    "observation_id": f"inat:{n // 2}",
                    "license": "CC BY",
                    "license_spdx": "CC-BY-4.0",
                    "author_key": f"inaturalist:u{n}",
                }
            )
    pq.write_table(pa.Table.from_pylist(rows), splits / "split_manifest.parquet")
    (splits / "labels.json").write_text(
        json.dumps({"classes": LABELS}), encoding="utf-8"
    )
    res = ps.pack(
        splits,
        images,
        tmp_path / "shards",
        hf_repo="x/y",
        hf_revision=HF_REV,
        train_shard_bytes=6000,
        eval_shard_bytes=4000,
    )
    assert res.ok, res.errors
    return tmp_path


def _cfg(root: Path, **train) -> dict:
    cfg = json.loads((REPO / "configs/train_baseline.json").read_text(encoding="utf-8"))
    cfg["data"].update(
        shards_dir=str(root / "shards"),
        labels=str(root / "splits/labels.json"),
        num_classes=3,
        image_size=32,
        num_workers=0,
        shuffle_buffer=8,
    )
    cfg["model"].update(name="tiny_test_cnn", pretrained=False)
    cfg["train"].update(
        epochs=2,
        batch_size=4,
        amp="off",
        freeze_backbone_epochs=1,
        ckpt_every_steps=2,
        log_every_steps=1,
    )
    cfg["train"].update(train)
    cfg["ema"]["decay"] = 0.9
    cfg["logging"]["trackio"] = False
    return tr.validate_config(cfg)


def test_shipped_config_is_valid() -> None:
    cfg = tr.load_config(REPO / "configs/train_baseline.json")
    assert cfg["data"]["num_classes"] == 67 and cfg["data"]["image_size"] == 224
    assert cfg["model"]["name"].startswith("tf_efficientnetv2_s")
    alt = tr.load_config(
        REPO / "configs/train_baseline.json",
        ['model.name="convnext_tiny.fb_in22k_ft_in1k"', "train.epochs=3"],
    )
    assert (
        alt["model"]["name"] == "convnext_tiny.fb_in22k_ft_in1k"
        and alt["train"]["epochs"] == 3
    )


@pytest.mark.parametrize(
    "override",
    [
        "train.label_smoothing=0.3",
        'train.amp="fp8"',
        'imbalance.strategy="oversample"',
        "train.freeze_backbone_epochs=99",
        "nope.x=1",
        "train.nope=1",
    ],
)
def test_invalid_config_rejected(override: str) -> None:
    with pytest.raises(tr.ConfigError):
        tr.load_config(REPO / "configs/train_baseline.json", [override])


def test_shard_index_checks(shards: Path) -> None:
    s = td.load_shard_index(
        shards / "shards",
        shards / "splits/labels.json",
        expected_num_classes=3,
        hf_revision=HF_REV,
        verify_sha256=True,
    )
    assert s.labels == LABELS and s.num_classes == 3
    assert sum(s.samples.values()) == 10 + 14 + 18
    assert len(s.shards["train"]) > 1
    with pytest.raises(td.ShardIndexError):
        td.load_shard_index(
            shards / "shards", shards / "splits/labels.json", expected_num_classes=67
        )
    with pytest.raises(td.ShardIndexError):
        td.load_shard_index(
            shards / "shards", shards / "splits/labels.json", hf_revision="f" * 40
        )
    (shards / "bad.json").write_text(
        json.dumps({"classes": list(reversed(LABELS))}), encoding="utf-8"
    )
    with pytest.raises(td.ShardIndexError):
        td.load_shard_index(shards / "shards", shards / "bad.json")


def _keys(ds: td.ShardStream, workers: int) -> list[str]:
    loader = torch.utils.data.DataLoader(ds, batch_size=3, num_workers=workers)
    return [k for _, _, ks, _ in loader for k in ks]


def test_stream_covers_each_sample_once_and_shuffles(shards: Path) -> None:
    s = td.load_shard_index(shards / "shards", shards / "splits/labels.json")
    tf = td.EvalTransform(size=16)
    ds = td.ShardStream(s.shards["train"], tf, shuffle=True, shuffle_buffer=5, seed=1)
    ds.set_epoch(0)
    a = _keys(ds, 0)
    assert len(a) == s.samples["train"] and len(set(a)) == len(a)
    ds.set_epoch(0)
    assert _keys(ds, 0) == a  # deterministic per epoch
    ds.set_epoch(1)
    b = _keys(ds, 0)
    assert sorted(b) == sorted(a) and b != a
    ds.set_epoch(0)
    c = _keys(ds, 2)  # split across workers: still every sample exactly once
    assert sorted(c) == sorted(a)
    plain = td.ShardStream(s.shards["val"], tf, shuffle=False)
    assert len(_keys(plain, 0)) == s.samples["val"]


def test_labels_and_meta_from_tar(shards: Path) -> None:
    s = td.load_shard_index(shards / "shards", shards / "splits/labels.json")
    samples = [x for p in s.shards["val"] for x in td.iter_tar_samples(p)]
    assert samples and all(x["meta"]["class_index"] == x["cls"] for x in samples)
    assert all(x["meta"]["species_slug"] == LABELS[x["cls"]] for x in samples)


@pytest.mark.parametrize(
    "wh", [(768, 576), (576, 768), (400, 300), (768, 512), (230, 700)]
)
def test_fast_eval_transform_matches_p1_reference(wh: tuple[int, int]) -> None:
    w, h = wh
    rng = np.random.default_rng(w * h)
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.stack(
        [
            128 + 100 * np.sin(xx / 37.0),
            128 + 100 * np.cos(yy / 23.0),
            (xx + yy) * 255 / (w + h),
        ],
        -1,
    )
    arr = np.clip(arr + rng.normal(0, 25, arr.shape), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    fast = td.EvalTransform(size=224)(img)
    exact = td.EvalTransform(size=224, exact_p1=True)(img)
    assert fast.shape == exact.shape == (3, 224, 224)
    diff = ((fast - exact).abs() * 127.5).round()  # grey levels
    assert float(diff.max()) <= 1.0  # only possible .5 rounding ties
    assert float((diff > 0).float().mean()) < 1e-3
    f32 = td.EvalTransform(size=224, float32=True)(img)
    diff32 = ((f32 - exact).abs() * 127.5).round()
    assert float(diff32.max()) <= 1.0 and float((diff32 > 0).float().mean()) < 5e-3


def test_train_augment_output() -> None:
    img = Image.new("RGB", (120, 90), (10, 200, 30))
    out = td.TrainAugment(size=32)(img, random.Random(0))
    assert (
        out.shape == (3, 32, 32)
        and float(out.min()) >= -1.0
        and float(out.max()) <= 1.0
    )


def test_shipped_256_config_is_valid_and_only_differs_as_documented() -> None:
    base = tr.load_config(REPO / "configs/train_baseline.json")
    cfg = tr.load_config(REPO / "configs/train_effv2s_256.json")
    assert cfg["data"]["image_size"] == 256 and cfg["data"]["num_classes"] == 67
    assert cfg["logging"]["trackio"] is False
    aug = cfg["augment"]
    assert aug["rotate_deg"] == 20.0 and aug["rotate_p"] == 0.5
    assert aug["jpeg_p"] == 0.4 and list(aug["jpeg_quality"]) == [40, 95]

    def strip(c: dict) -> dict:
        c = json.loads(json.dumps(c))
        c.pop("_comment", None)
        c["data"].pop("image_size")
        c["logging"].pop("trackio")
        for k in ("rotate_deg", "rotate_p", "jpeg_p", "jpeg_quality"):
            c["augment"].pop(k, None)
        return c

    assert strip(cfg) == strip(base)


@pytest.mark.parametrize(
    "override",
    [
        "augment.rotate_p=1.5",
        "augment.jpeg_p=-0.1",
        "augment.rotate_deg=90",
        "augment.jpeg_quality=[95,40]",
        "augment.jpeg_quality=[0,50]",
    ],
)
def test_invalid_aug_config_rejected(override: str) -> None:
    cfg = json.loads((REPO / "configs/train_effv2s_256.json").read_text("utf-8"))
    with pytest.raises(tr.ConfigError):
        tr.validate_config(tr.apply_overrides(cfg, [override]))


def _plain_aug(**kw: object) -> td.TrainAugment:
    return td.TrainAugment(
        size=48,
        crop_scale=(1.0, 1.0),
        crop_ratio=(1.0, 1.0),
        hflip=0.0,
        brightness=0.0,
        contrast=0.0,
        saturation=0.0,
        blur_p=0.0,
        **kw,  # type: ignore[arg-type]
    )


def test_new_augs_off_by_default_keep_baseline_stream() -> None:
    img = Image.fromarray(
        np.random.default_rng(1).integers(0, 255, (60, 80, 3), np.uint8)
    )
    a = td.TrainAugment(size=32)(img, random.Random(5))
    b = td.TrainAugment(size=32, rotate_deg=20.0, jpeg_quality=(40, 95))(
        img, random.Random(5)
    )  # probabilities still 0 -> identical output and RNG consumption
    assert torch.equal(a, b)


def test_rotation_has_no_black_corners_and_changes_pixels() -> None:
    flat = Image.new("RGB", (90, 60), (200, 180, 40))
    out = _plain_aug(rotate_deg=20.0, rotate_p=1.0)(flat, random.Random(3))
    assert torch.allclose(out, out[:, :1, :1].expand_as(out), atol=1e-4)  # reflect fill
    grad = Image.fromarray(
        np.tile(np.arange(80, dtype=np.uint8) * 3, (60, 1))[..., None].repeat(3, 2)
    )
    rot = _plain_aug(rotate_deg=20.0, rotate_p=1.0)(grad, random.Random(3))
    ref = _plain_aug()(grad, random.Random(3))
    assert rot.shape == ref.shape == (3, 48, 48) and not torch.equal(rot, ref)


def test_rotation_angle_bounded() -> None:
    aug = _plain_aug(rotate_deg=10.0, rotate_p=1.0)
    img = Image.new("RGB", (48, 48), (0, 0, 0))
    img.paste((255, 255, 255), (0, 20, 48, 28))  # horizontal bar
    for seed in range(20):
        out = aug._rotate(img, random.Random(seed))
        ys, xs = np.nonzero(np.asarray(out)[..., 0] > 128)
        slope = np.polyfit(xs, ys, 1)[0]
        assert abs(np.degrees(np.arctan(slope))) <= 10.5


def test_jpeg_recompression_is_lossy_and_quality_bounded() -> None:
    noisy = Image.fromarray(
        np.random.default_rng(2).integers(0, 255, (64, 64, 3), np.uint8)
    )
    aug = _plain_aug(jpeg_p=1.0, jpeg_quality=(40, 40))
    out = aug._recompress(noisy, random.Random(0))
    assert out.size == noisy.size and out.mode == "RGB"
    assert not np.array_equal(np.asarray(out), np.asarray(noisy))
    full = aug(noisy, random.Random(0))
    assert (
        full.shape == (3, 48, 48)
        and float(full.min()) >= -1.0
        and float(full.max()) <= 1.0
    )


def test_class_weights_sqrt_inverse() -> None:
    counts = [40, 160, 2560]
    w = td.class_weights(counts, 0.5)
    assert np.isclose(sum(c * x for c, x in zip(counts, w)) / sum(counts), 1.0)
    assert np.isclose(w[0] / w[2], 8.0) and np.isclose(w[0] / w[1], 2.0)
    with pytest.raises(ValueError):
        td.class_weights([0, 3])


def test_schedule_freeze_warmup_cosine() -> None:
    s = tr.Schedule(total=100, warmup=10, freeze=20, min_ratio=0.01)
    assert s.factor("backbone", 0) == 0.0 and s.factor("backbone", 19) == 0.0
    assert 0 < s.factor("backbone", 20) < s.factor("backbone", 29) <= 1.0
    assert s.factor("head", 0) < s.factor("head", 9)
    assert abs(s.factor("head", 100) - 0.01) < 1e-9


def test_metrics_and_temperature() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, 2000)
    logits = rng.normal(0, 1, (2000, 4))
    logits[np.arange(2000), labels] += 2.0
    logits *= 3.0  # over-confident
    m = tm.classification_metrics(logits, labels, 4)
    assert 0 < m["top1"] <= m["top5"] == 1.0 and len(m["confusion"]) == 4
    t = tm.fit_temperature(logits, labels)
    assert t > 1.2  # scaled-up logits are over-confident
    assert tm.nll(logits, labels, t) < tm.nll(logits, labels, 1.0)
    assert tm.ece(logits, labels, t)["ece"] < tm.ece(logits, labels, 1.0)["ece"]
    e = tm.energy(np.array([[0.0, 0.0]]), 1.0)
    assert np.isclose(e[0], -np.log(2.0))


def test_one_step_train_resume_and_evaluate(shards: Path) -> None:
    cfg = _cfg(shards)
    run = shards / "runs" / "r1"
    r1 = tr.train(cfg, run, max_steps=2, device=torch.device("cpu"), hf_revision=HF_REV)
    assert r1["stopped"] and not r1["finished"] and r1["global_step"] == 2
    ck = torch.load(run / "checkpoints/last.pt", weights_only=False)
    assert ck["global_step"] == 2 and ck["epoch"] == 0 and ck["micro_in_epoch"] == 2
    r2 = tr.train(cfg, run, device=torch.device("cpu"), hf_revision=HF_REV)  # resumes
    assert r2["finished"] and r2["epoch"] == 2
    hist = json.loads((run / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [0, 1]
    assert (run / "checkpoints/best.pt").is_file()
    ck = torch.load(run / "checkpoints/last.pt", weights_only=False)
    assert ck["resume_round"] == 1
    logs = [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines()]
    assert any(x.get("frozen_backbone") for x in logs) and any(
        x.get("frozen_backbone") is False for x in logs
    )
    # changing the config of an existing run is refused
    with pytest.raises(tr.ConfigError):
        tr.train(_cfg(shards, label_smoothing=0.05), run, device=torch.device("cpu"))

    m = ev.evaluate_run(
        run,
        ["val", "test"],
        device=torch.device("cpu"),
        num_workers=0,
        coverage_csv=REPO / "configs/pokrycie-67.csv",
        pairs_json=REPO / "configs/karty_sobowtory.json",
    )
    out = run / "eval"
    for f in (
        "metrics.json",
        "report.md",
        "calibration.json",
        "high_stakes_report.json",
        "high_stakes_report.md",
        "logits_val.npz",
        "logits_test.npz",
    ):
        assert (out / f).is_file(), f
    assert m["splits"]["test"]["n"] == len(np.load(out / "logits_test.npz")["labels"])
    schema = json.loads(
        (REPO / "schemas/model-manifest.schema.json").read_text(encoding="utf-8")
    )
    sub = dict(schema["properties"]["calibration"], **{"$defs": schema["$defs"]})
    cal = json.loads((out / "calibration.json").read_text())
    jsonschema.validate(cal, sub)
    assert cal["fitSplit"] == "val" and cal["nTest"] == m["splits"]["test"]["n"]


def test_high_stakes_report_rates() -> None:
    names = ["a_edible", "b_toxic", "c_other"]
    labels = np.array([1, 1, 1, 1, 0, 0])
    preds = np.array([1, 0, 0, 2, 0, 1])
    logits = np.eye(3)[preds] * 5
    r = ev.high_stakes_report(
        "val",
        logits,
        labels,
        ["o1", "o1", "o2", "", "o3", "o4"],
        list("abcdef"),
        names,
        ["b_toxic"],
        [{"pair": ["a_edible", "b_toxic"], "group": "g"}],
        {"a_edible": "jadalny", "b_toxic": "śmiertelny"},
    )
    hs = r["high_stakes_classes"][0]
    assert hs["recall"] == 0.25 and hs["n_images"] == 4 and hs["n_observations"] == 3
    pair = r["pairs"][0]
    assert (
        pair["b_toxic->a_edible"]["rate"] == 0.5
        and pair["a_edible->b_toxic"]["rate"] == 0.5
    )
    assert pair["toxic_to_edible"] == ["b_toxic->a_edible"]
    assert (
        r["toxic_predicted_as_any_edible_rate"] == 0.5
        and "TBD" in r["gate"]["threshold"]
    )


def test_cli_train_then_eval(
    shards: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(_cfg(shards, epochs=2)), encoding="utf-8")
    rc = tr.main(
        [
            "--config",
            str(cfg_path),
            "--run-id",
            "cli",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert (tmp_path / "runs/cli/eval/metrics.json").is_file()
    assert (
        json.loads((tmp_path / "runs/cli/status.json").read_text())["phase"]
        == "finished"
    )
    m = json.loads((tmp_path / "runs/cli/eval/metrics.json").read_text())
    assert set(m["splits"]) == {"val"}  # test only when asked explicitly


def test_evaluate_val_subset_manifest(shards: Path, tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    cfg = _cfg(shards)
    run = shards / "runs" / "subset"
    tr.train(cfg, run, device=torch.device("cpu"), hf_revision=HF_REV)
    full = ev.evaluate_run(
        run,
        ["val"],
        device=torch.device("cpu"),
        num_workers=0,
        coverage_csv=REPO / "configs/pokrycie-67.csv",
        pairs_json=REPO / "configs/karty_sobowtory.json",
    )
    table = pq.read_table(shards / "splits" / "split_manifest.parquet")
    rows = [r for r in table.to_pylist() if r["split"] == "val"]
    assert len(rows) >= 2
    ref = tmp_path / "ref_split_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(rows[:-1], schema=table.schema), ref)
    sub = ev.evaluate_run(
        run,
        ["val"],
        device=torch.device("cpu"),
        num_workers=0,
        coverage_csv=REPO / "configs/pokrycie-67.csv",
        pairs_json=REPO / "configs/karty_sobowtory.json",
        val_subset_manifest=ref,
    )
    assert sub["splits"]["val"]["n"] == len(rows) - 1
    assert full["splits"]["val"]["n"] == len(rows)
    assert (run / "eval" / "val_subset" / "metrics.json").is_file()
    assert sub["val_subset"]["reference_val_images"] == len(rows) - 1
    # a reference image missing from the current val split is an error
    bad = table.to_pylist()
    extra = dict(next(r for r in bad if r["split"] == "train"), split="val")
    pq.write_table(pa.Table.from_pylist(rows + [extra]), ref)
    with pytest.raises(ValueError, match="val subset"):
        ev.evaluate_run(
            run,
            ["val"],
            device=torch.device("cpu"),
            num_workers=0,
            coverage_csv=REPO / "configs/pokrycie-67.csv",
            pairs_json=REPO / "configs/karty_sobowtory.json",
            val_subset_manifest=ref,
        )
