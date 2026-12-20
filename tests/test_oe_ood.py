"""OE, asymmetric safety loss, off-by-default parity and the calibrate_ood gate (CPU only)."""

import csv
import hashlib
import io
import json
from pathlib import Path

import jsonschema
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from torch import nn

from grzybobranie_ml import calibrate_ood as co
from grzybobranie_ml import oe
from grzybobranie_ml import train as tr
from grzybobranie_ml import train_data as td
from grzybobranie_ml import train_metrics as tm

REPO = Path(__file__).resolve().parents[1]

# reuse the shard fixture and tiny config helper of the training tests
import test_train as tt

HF_REV, _cfg = tt.HF_REV, tt._cfg
shards = tt.shards  # the shard fixture of the training tests

# --------------------------------------------------------------------------- OE loss


def test_energy_oe_loss_zero_inside_margins_and_positive_outside() -> None:
    loss = oe.EnergyBoundedOELoss(margin_in=-7.0, margin_out=-3.0)
    confident = torch.tensor([[20.0, 0.0, 0.0]])  # E ~ -20 < margin_in
    flat = torch.zeros(1, 3)  # E = -log 3 ~ -1.1 > margin_out
    assert float(loss(confident, flat)) == pytest.approx(0.0, abs=1e-6)
    assert float(loss(flat, confident)) > 10.0  # both sides violated
    # energy matches the numpy reference used by evaluate
    z = torch.randn(5, 7)
    np.testing.assert_allclose(
        loss.energy(z).numpy(), tm.energy(z.numpy(), 1.0), rtol=1e-5, atol=1e-5
    )


def test_energy_oe_loss_hinge_is_quadratic_then_linear_and_has_gradients() -> None:
    loss = oe.EnergyBoundedOELoss(margin_in=-7.0, margin_out=-3.0, beta=2.0)
    v = torch.tensor([0.5, 2.0, 10.0])
    h = loss._hinge(v)
    assert h.tolist() == pytest.approx([0.125, 2.0, 18.0])
    z_in = torch.zeros(4, 3, requires_grad=True)
    z_out = torch.full((4, 3), 5.0, requires_grad=True)
    loss(z_in, z_out).backward()
    assert z_in.grad.abs().sum() > 0 and z_out.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "kw", [{"temperature": 0.0}, {"margin_in": -1.0, "margin_out": -2.0}]
)
def test_energy_oe_loss_rejects_bad_params(kw: dict) -> None:
    with pytest.raises(ValueError):
        oe.EnergyBoundedOELoss(**kw)


# --------------------------------------------------------------------------- safety loss


def test_danger_mask_from_repo_cards() -> None:
    toxic, edible, pairs = oe.toxic_edible_from_pairs_json(
        REPO / "configs/karty_sobowtory.json"
    )
    labels = sorted(toxic | edible)
    m = oe.danger_mask(labels, toxic, edible, pairs, general_weight=0.25)
    idx = {s: i for i, s in enumerate(labels)}
    assert "amanita_phalloides" in toxic and "russula_virescens" in edible
    assert m[idx["amanita_phalloides"], idx["russula_virescens"]] == 1.0
    for e in edible:  # edible rows carry no penalty
        assert float(m[idx[e]].sum()) == 0.0
    t = next(iter(toxic))
    assert set(m[idx[t]].unique().tolist()) <= {0.0, 0.25, 1.0}


def test_safety_loss_equals_ce_at_lambda_zero_and_penalises_toxic_to_edible() -> None:
    labels = ["edible_a", "toxic_b", "other_c"]
    mask = oe.danger_mask(labels, {"toxic_b"}, {"edible_a"}, [("toxic_b", "edible_a")])
    w = torch.tensor([1.0, 2.0, 0.5])
    z = torch.randn(6, 3)
    y = torch.tensor([0, 1, 2, 1, 0, 1])
    ce = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)(z, y)
    off = oe.SafetyCrossEntropyLoss(mask, w, 0.1, safety_lambda=0.0)(z, y)
    assert float(off) == pytest.approx(float(ce), rel=1e-6)
    on = oe.SafetyCrossEntropyLoss(mask, w, 0.1, safety_lambda=1.0)
    # toxic target predicted as edible costs more than as the neutral class
    to_edible = torch.tensor([[5.0, 0.0, 0.0]])
    to_other = torch.tensor([[0.0, 0.0, 5.0]])
    t = torch.tensor([1])
    assert float(on(to_edible, t)) > float(on(to_other, t)) + 1.0
    # edible target: same loss with or without safety
    e = torch.tensor([0])
    base = oe.SafetyCrossEntropyLoss(mask, w, 0.1, 0.0)
    assert float(on(to_other, e)) == pytest.approx(float(base(to_other, e)))


# --------------------------------------------------------------------------- OE manifest


def _oe_set(
    tmp_path: Path, n: int = 6, license_: str = "CC0"
) -> tuple[Path, list[dict]]:
    root = tmp_path / "oe"
    rows = []
    for i in range(n):
        buf = io.BytesIO()
        Image.fromarray(np.full((20, 24, 3), 20 * i, np.uint8)).save(buf, format="JPEG")
        rel = f"images/moss/m{i}.jpg"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(buf.getvalue())
        rows.append(
            {
                "photo_id": f"commons_{i}",
                "observation_id": f"commons_obs_{i}",
                "category": "moss",
                "license": license_,
                "license_url": "http://creativecommons.org/publicdomain/zero/1.0/",
                "image_url": f"https://example.org/m{i}.jpg?x=1",
                "source_url": f"https://example.org/wiki/m{i}",
                "original_sha256": hashlib.sha256(b"orig%d" % i).hexdigest(),
                "sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
                "local_path": rel,
            }
        )
    with open(root / "oe_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return root, rows


def test_check_oe_manifest_ok_and_detects_overlap_license_and_files(
    tmp_path: Path,
) -> None:
    root, rows = _oe_set(tmp_path)
    ref = [
        {"sha256": "f" * 64, "observation_id": "inat:1", "image_url": "https://x/y.jpg"}
    ]
    rep = oe.check_oe_manifest(root / "oe_manifest.csv", root, ref)
    assert rep["ok"], rep["problems"]
    assert rep["rows"] == 6 and rep["categories"] == {"moss": 6}
    # overlap on sha256, observation id and canonical URL (query string ignored)
    ref2 = ref + [
        {"sha256": rows[0]["sha256"]},
        {"observation_id": rows[1]["observation_id"]},
        {"image_url": "HTTPS://EXAMPLE.org/m2.jpg"},
    ]
    probs = oe.check_oe_manifest(root / "oe_manifest.csv", root, ref2)["problems"]
    cols = {p.get("column") for p in probs if p["problem"] == "overlap_with_dataset"}
    assert cols == {"sha256", "observation_id", "image_url"}
    # a missing and a modified image are both reported
    (root / rows[3]["local_path"]).unlink()
    (root / rows[4]["local_path"]).write_bytes(b"not the same bytes")
    kinds = {
        p["problem"]
        for p in oe.check_oe_manifest(root / "oe_manifest.csv", root, ref)["problems"]
    }
    assert {"image_missing", "image_sha256_mismatch"} <= kinds


def test_check_oe_manifest_rejects_non_cc0_and_ood_location(tmp_path: Path) -> None:
    root, _ = _oe_set(tmp_path, license_="CC BY")
    kinds = {
        p["problem"]
        for p in oe.check_oe_manifest(root / "oe_manifest.csv", root, [])["problems"]
    }
    assert "not_cc0_total" in kinds
    inside, _ = _oe_set(tmp_path / "data" / "ood-v1")
    kinds = {
        p["problem"]
        for p in oe.check_oe_manifest(inside / "oe_manifest.csv", inside, [])[
            "problems"
        ]
    }
    assert "oe_inside_ood_v1" in kinds


def test_oe_dataset_is_deterministic_and_leaves_global_rng_alone(
    tmp_path: Path,
) -> None:
    root, rows = _oe_set(tmp_path)
    tf = td.TrainAugment(size=16)
    ds = oe.OEImageDataset(rows, root, tf, seed=7)
    torch.manual_seed(0)
    before = torch.get_rng_state()
    a = ds[2]
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(a, ds[2]) and a.shape == (3, 16, 16)
    ds.set_epoch(1)
    assert not torch.equal(a, ds[2])


def test_oe_cli_check(tmp_path: Path) -> None:
    root, rows = _oe_set(tmp_path)
    sm = tmp_path / "split_manifest.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"sha256": "a" * 64, "observation_id": "inat:9", "split": "ood"}]
        ),
        sm,
    )
    out = tmp_path / "rep.json"
    assert (
        oe.main(
            [
                "check",
                "--manifest",
                str(root / "oe_manifest.csv"),
                "--split-manifest",
                str(sm),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["ok"]
    pq.write_table(
        pa.Table.from_pylist([{"sha256": rows[0]["sha256"], "split": "val"}]), sm
    )
    assert (
        oe.main(
            [
                "check",
                "--manifest",
                str(root / "oe_manifest.csv"),
                "--split-manifest",
                str(sm),
            ]
        )
        == 2
    )


# --------------------------------------------------------------------------- training integration


def test_shipped_configs_have_no_oe_sections_and_hash_is_unchanged() -> None:
    for name in ("train_baseline.json", "train_effv2s_256.json"):
        cfg = tr.load_config(REPO / "configs" / name)
        assert "oe" not in cfg and "safety_loss" not in cfg
    # adding the sections switched off would change the hash, so they stay absent;
    # the run-config hash of the 256 px runs is pinned here
    assert (
        tr.config_hash(tr.load_config(REPO / "configs/train_effv2s_256.json"))
        == "282afeb8a554"
    )


def test_oe_template_config_is_valid() -> None:
    cfg = tr.load_config(REPO / "configs/train_effv2s_256_oe.json")
    base = tr.load_config(REPO / "configs/train_effv2s_256.json")
    assert cfg["oe"]["enabled"] is True and cfg["oe"]["lambda"] > 0
    assert cfg["safety_loss"]["enabled"] is False
    rest = {k: v for k, v in cfg.items() if k not in ("oe", "safety_loss", "_comment")}
    assert rest == {k: v for k, v in base.items() if k != "_comment"}


@pytest.mark.parametrize(
    "section",
    [
        {
            "oe": {
                "enabled": True,
                "manifest": "x.csv",
                "lambda": 0.1,
                "margin_in": -1.0,
                "margin_out": -2.0,
            }
        },
        {
            "oe": {
                "enabled": True,
                "manifest": "x.csv",
                "lambda": -0.1,
                "margin_in": -7.0,
                "margin_out": -3.0,
            }
        },
        {"oe": {"enabled": True, "lambda": 0.1, "margin_in": -7.0, "margin_out": -3.0}},
        {"oe": {"enabled": False, "bogus": 1}},
        {"safety_loss": {"enabled": True, "lambda": -1.0}},
    ],
)
def test_invalid_oe_sections_rejected(shards: Path, section: dict) -> None:
    cfg = dict(_cfg(shards), **section)
    with pytest.raises(tr.ConfigError):
        tr.validate_config(cfg)


def _train_weights(cfg: dict, run: Path) -> dict[str, torch.Tensor]:
    tr.train(cfg, run, max_steps=4, device=torch.device("cpu"), hf_revision=HF_REV)
    return torch.load(run / "checkpoints/last.pt", weights_only=False)["model"]


def test_off_by_default_parity(shards: Path) -> None:
    """Disabled OE / safety sections give bit-identical weights to no sections at all."""
    base = _cfg(shards, epochs=3)
    w0 = _train_weights(base, shards / "runs" / "plain")
    off = dict(
        base,
        oe={"enabled": False},
        safety_loss={"enabled": False, "lambda": 0.5},
    )
    w1 = _train_weights(tr.validate_config(off), shards / "runs" / "off")
    assert w0.keys() == w1.keys()
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


def test_train_with_oe_and_safety_loss_runs_and_logs(
    shards: Path, tmp_path: Path
) -> None:
    root, _ = _oe_set(tmp_path, n=8)
    cfg = _cfg(shards, epochs=2, freeze_backbone_epochs=0)
    cfg["data"]["split_manifest"] = str(shards / "splits/split_manifest.parquet")
    cfg["oe"] = {
        "enabled": True,
        "manifest": str(root / "oe_manifest.csv"),
        "lambda": 0.1,
        "margin_in": -7.0,
        "margin_out": -3.0,
        "batch_size": 2,
        "num_workers": 0,
    }
    cfg["safety_loss"] = {"enabled": True, "lambda": 0.5, "general_weight": 0.25}
    cfg = tr.validate_config(cfg)
    run = shards / "runs" / "oe"
    res = tr.train(cfg, run, device=torch.device("cpu"), hf_revision=HF_REV)
    assert res["finished"]
    logs = [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines()]
    oe_logs = [x["oe_loss"] for x in logs if "oe_loss" in x]
    assert oe_logs and all(np.isfinite(oe_logs))


def test_train_refuses_oe_overlapping_the_dataset(shards: Path, tmp_path: Path) -> None:
    root, rows = _oe_set(tmp_path, n=4)
    sm = pq.read_table(shards / "splits/split_manifest.parquet").to_pylist()
    rows[0]["sha256"] = sm[0]["sha256"]
    with open(root / "oe_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cfg = _cfg(shards, epochs=2, freeze_backbone_epochs=0)
    cfg["data"]["split_manifest"] = str(shards / "splits/split_manifest.parquet")
    cfg["oe"] = {
        "enabled": True,
        "manifest": str(root / "oe_manifest.csv"),
        "lambda": 0.1,
        "margin_in": -7.0,
        "margin_out": -3.0,
        "num_workers": 0,
    }
    with pytest.raises(tr.ConfigError, match="OE manifest rejected"):
        tr.train(
            tr.validate_config(cfg),
            shards / "runs" / "bad",
            device=torch.device("cpu"),
            hf_revision=HF_REV,
        )


# --------------------------------------------------------------------------- calibrate_ood


def test_auroc_fpr_threshold_on_known_distributions() -> None:
    id_e = np.linspace(-10, -5, 101)
    ood_far = np.linspace(0, 5, 50)
    assert co.auroc(id_e, ood_far) == 1.0
    assert co.auroc(id_e, id_e) == pytest.approx(0.5)
    thr = co.threshold_at_tpr(id_e, 0.95)
    assert np.mean(id_e <= thr) >= 0.95 and thr == pytest.approx(-5.25)
    g = co.gate_metrics(id_e, np.concatenate([ood_far, [-6.0, -9.0]]), 0.95)
    assert g["fpr"] == pytest.approx(2 / 52) and g["id_keep_rate"] >= 0.95
    rng = np.random.default_rng(0)
    a, b = rng.normal(-8, 1, 2000), rng.normal(-6, 1, 2000)
    # analytic AUROC for two unit normals 2 apart: Phi(2 / sqrt 2) ~ 0.9214
    assert co.auroc(a, b) == pytest.approx(0.9214, abs=0.01)
    with pytest.raises(ValueError):
        co.threshold_at_tpr(a, 0.0)


def _synthetic_logits(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = 5
    y = rng.integers(0, k, 600)
    z = rng.normal(0, 1, (600, k))
    z[np.arange(600), y] += 6.0  # confident, mostly correct ID
    ood = rng.normal(0, 1, (200, k))  # flat OOD
    return z, y, ood


def test_build_report_and_schema_valid_fragment() -> None:
    z, y, ood = _synthetic_logits()
    labels = [f"c{i}" for i in range(5)]
    rep = co.build_report(
        z, y, ood, labels=labels, ood_sha256=["b" * 64, "a" * 64], ood_name="ood-test"
    )
    assert rep["n_val"] == 600 and rep["n_ood"] == 200
    assert rep["temperature"] == pytest.approx(tm.fit_temperature(z, y))
    assert rep["auroc"] > 0.95 and rep["fpr_at_95_tpr"] < 0.2
    g = rep["gates"]["0.95"]
    assert g["id_keep_rate"] >= 0.95 and set(rep["gates"]) == {"0.90", "0.95"}
    assert rep["gates"]["0.90"]["energy_threshold"] <= g["energy_threshold"]
    assert rep["val"]["ece"]["T"] <= rep["val"]["ece"]["T1"] + 1e-9
    frag = rep["manifest_fragment"]
    assert frag["ood"]["energyThreshold"] == g["energy_threshold"]
    assert frag["ood"]["dataset"]["sha256"] == co.dataset_fingerprint(
        ["a" * 64, "b" * 64]
    )
    schema = json.loads(
        (REPO / "schemas/model-manifest.schema.json").read_text(encoding="utf-8")
    )
    for key in ("calibration", "ood"):
        jsonschema.validate(
            frag[key], dict(schema["properties"][key], **{"$defs": schema["$defs"]})
        )
    md = co.report_markdown(rep, {"run": "r", "ood_name": "ood-test"})
    assert "AUROC" in md and "0.95" in md


def test_calibrate_run_end_to_end_uses_val_and_ood_only(
    shards: Path, tmp_path: Path
) -> None:
    cfg = _cfg(shards, epochs=2)
    run = shards / "runs" / "c1"
    tr.train(cfg, run, device=torch.device("cpu"), hf_revision=HF_REV)
    # ood rows: new images that are not in any shard, plus a split manifest that lists them
    images = tmp_path / "hf"
    rows = pq.read_table(shards / "splits/split_manifest.parquet").to_pylist()
    for i in range(7):
        buf = io.BytesIO()
        Image.fromarray(np.full((30, 40, 3), 30 * i, np.uint8)).save(buf, format="JPEG")
        rel = f"images/ood-v1/x/{i}.jpg"
        (images / rel).parent.mkdir(parents=True, exist_ok=True)
        (images / rel).write_bytes(buf.getvalue())
        rows.append(
            dict(
                rows[0],
                path=rel,
                sha256=hashlib.sha256(buf.getvalue()).hexdigest(),
                split="ood",
                class_index=None,
                species_slug="x",
            )
        )
    sm = tmp_path / "split_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(rows), sm)
    out = tmp_path / "ood_out"
    rep = co.calibrate_run(
        run,
        ood_images_dir=images,
        out_dir=out,
        split_manifest=sm,
        device=torch.device("cpu"),
        num_workers=0,
        batch_size=4,
    )
    n_val = sum(1 for r in rows if r["split"] == "val")
    assert rep["n_val"] == n_val and rep["n_ood"] == 7
    assert rep["meta"]["splits_used"] == ["val", "ood"]
    for f in (
        "ood_report.json",
        "ood_report.md",
        "manifest_fragment.json",
        "logits_ood.npz",
    ):
        assert (out / f).is_file(), f
    assert not (
        run / "eval"
    ).exists()  # nothing written into the run when --out is given
    # a corrupted OOD image is refused (sha256 check)
    (images / rows[-1]["path"]).write_bytes(b"x")
    with pytest.raises(ValueError, match="sha256"):
        co.calibrate_run(
            run,
            ood_images_dir=images,
            out_dir=out,
            split_manifest=sm,
            device=torch.device("cpu"),
            num_workers=0,
        )
