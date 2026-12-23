"""Temperature calibration and the energy OOD gate on val + ood-v1 (never test).

Ported 20.12.2026 from the Antigravity `calibrate_ood.py` (P4) and adapted to `main`:
checkpoints of `grzybobranie_ml.train` (`best.pt` holds the selected weights, EMA or raw),
val from the WebDataset shards, and ood-v1 rows of the frozen split manifest (`split = "ood"`,
not packed into shards) read from a local copy of the HF images with the same P1
preprocessing (`EvalTransform`). Each OOD image is checked against its manifest sha256.

Usage::

    python -m grzybobranie_ml.calibrate_ood --run runs/effv2s-256-01 \
        --ood-images-dir /home/bubolka/hf-768/upload --out /tmp/ood_check_256_01

Outputs (`--out`, default `<run>/eval/ood/`): `ood_report.json`, `ood_report.md`,
`manifest_fragment.json` (`calibration` + `ood` objects of
`schemas/model-manifest.schema.json`) and `logits_ood.npz`.

The threshold is set on val only: `energyThreshold` is the energy below which
`--tpr` (default 95 %) of val images are kept. OOD images are used only to measure
AUROC and FPR at that threshold. `calibration.calibrated` stays false here because the
schema requires `eceTest` / `nTest`, which only a test evaluation may fill.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from grzybobranie_ml import train_metrics as tm

DEFAULT_TPRS = (0.90, 0.95)


# --------------------------------------------------------------------------- pure metrics


def auroc(id_energy: np.ndarray, ood_energy: np.ndarray) -> float:
    """P(score_id > score_ood) with score = -energy; ties count 1/2 (Mann-Whitney U)."""
    a = -np.asarray(id_energy, dtype=np.float64)
    b = -np.asarray(ood_energy, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("auroc needs ID and OOD samples")
    ranks = rankdata(np.concatenate([a, b]))
    u = ranks[: a.size].sum() - a.size * (a.size + 1) / 2
    return float(u / (a.size * b.size))


def threshold_at_tpr(id_energy: np.ndarray, tpr: float = 0.95) -> float:
    """Smallest observed val energy that keeps >= tpr of val (accept if E <= threshold)."""
    if not 0 < tpr <= 1:
        raise ValueError("tpr must be in (0, 1]")
    e = np.asarray(id_energy, dtype=np.float64)
    return float(np.quantile(e, tpr, method="higher"))


def gate_metrics(
    id_energy: np.ndarray, ood_energy: np.ndarray, tpr: float = 0.95
) -> dict[str, float]:
    thr = threshold_at_tpr(id_energy, tpr)
    return {
        "target_tpr": tpr,
        "energy_threshold": thr,
        "id_keep_rate": float(np.mean(np.asarray(id_energy) <= thr)),
        "fpr": float(np.mean(np.asarray(ood_energy) <= thr)),
    }


def dataset_fingerprint(sha256s: Sequence[str]) -> str:
    """sha256 over the sorted image sha256 list (identifies the OOD set, order-free)."""
    return hashlib.sha256("\n".join(sorted(sha256s)).encode()).hexdigest()


def build_report(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    ood_logits: np.ndarray,
    *,
    labels: Sequence[str],
    ood_sha256: Sequence[str],
    ood_name: str,
    ece_bins: int = 15,
    tprs: Sequence[float] = DEFAULT_TPRS,
) -> dict[str, Any]:
    val_logits = np.asarray(val_logits, dtype=np.float64)
    ood_logits = np.asarray(ood_logits, dtype=np.float64)
    t = float(tm.fit_temperature(val_logits, val_labels))
    e_val, e_ood = tm.energy(val_logits, t), tm.energy(ood_logits, t)
    e_val1, e_ood1 = tm.energy(val_logits, 1.0), tm.energy(ood_logits, 1.0)
    gates = {f"{p:.2f}": gate_metrics(e_val, e_ood, p) for p in tprs}
    main_gate = gates[f"{max(tprs):.2f}"] if 0.95 not in tprs else gates["0.95"]
    accepted = ood_logits[e_ood <= main_gate["energy_threshold"]].argmax(1)
    ece_t1 = tm.ece(val_logits, val_labels, 1.0, ece_bins)["ece"]
    ece_t = tm.ece(val_logits, val_labels, t, ece_bins)["ece"]
    report = {
        "n_val": int(val_logits.shape[0]),
        "n_ood": int(ood_logits.shape[0]),
        "num_classes": len(labels),
        "temperature": t,
        "val": {
            "top1": float(np.mean(val_logits.argmax(1) == val_labels)),
            "nll": {
                "T1": tm.nll(val_logits, val_labels, 1.0),
                "T": tm.nll(val_logits, val_labels, t),
            },
            "ece": {"T1": ece_t1, "T": ece_t, "bins": ece_bins},
        },
        "energy": {
            "val": tm.describe(e_val),
            "ood": tm.describe(e_ood),
        },
        "auroc": auroc(e_val, e_ood),
        "auroc_T1": auroc(e_val1, e_ood1),
        "fpr_at_95_tpr": gate_metrics(e_val, e_ood, 0.95)["fpr"],
        "gates": gates,
        "ood_accepted_top_predictions": [
            {"class": labels[i], "n": int(n)}
            for i, n in Counter(accepted.tolist()).most_common(10)
        ],
    }
    report["manifest_fragment"] = {
        "calibration": {
            "calibrated": False,
            "method": "temperature",
            "temperature": t,
            "fitSplit": "val",
            "eceBins": int(ece_bins),
            "eceVal": float(ece_t),
            "measuredOn": "float",
        },
        "ood": {
            "method": "energy",
            "energyTemperature": t,
            "energyThreshold": main_gate["energy_threshold"],
            "dataset": {
                "name": ood_name,
                "sha256": dataset_fingerprint(ood_sha256),
                "nCalibration": int(ood_logits.shape[0]),
            },
        },
    }
    return report


def report_markdown(rep: dict[str, Any], meta: dict[str, Any]) -> str:
    g = rep["gates"]
    lines = [
        f"# OOD gate - {meta.get('run', '')}",
        "",
        f"- checkpoint: {meta.get('checkpoint')} (epoch {meta.get('checkpoint_epoch')}, {meta.get('checkpoint_variant')})",
        f"- val n = {rep['n_val']}, ood n = {rep['n_ood']} ({meta.get('ood_name')}); test not used",
        (
            f"- T = {rep['temperature']:.4f}; val ECE {rep['val']['ece']['T1']:.4f} -> "
            f"{rep['val']['ece']['T']:.4f}; NLL {rep['val']['nll']['T1']:.4f} -> "
            f"{rep['val']['nll']['T']:.4f}"
        ),
        f"- AUROC (energy, T) = {rep['auroc']:.4f}; AUROC (T = 1) = {rep['auroc_T1']:.4f}",
        "",
        "| target val keep | energy threshold | val keep | OOD accepted (FPR) |",
        "|---|---|---|---|",
    ]
    for k, v in g.items():
        lines.append(
            f"| {k} | {v['energy_threshold']:.4f} | {v['id_keep_rate']:.4f} | {v['fpr']:.4f} |"
        )
    lines += [
        "",
        "OOD images accepted at the 95 % gate, most common predicted classes:",
        "",
    ]
    lines += [f"- {x['class']}: {x['n']}" for x in rep["ood_accepted_top_predictions"]]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- I/O


def load_ood_rows(split_manifest: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    t = pq.read_table(
        split_manifest, columns=["path", "sha256", "species_slug", "split"]
    )
    rows = [r for r in t.to_pylist() if r["split"] == "ood"]
    if not rows:
        raise ValueError(f"no split == 'ood' rows in {split_manifest}")
    return rows


class OODImages:
    """Map-style dataset: (P1 tensor, index) for ood rows; verifies sha256 of each file."""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        images_dir: Path,
        transform: Any,
        verify_sha: bool = True,
    ) -> None:
        self.rows = list(rows)
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.verify_sha = verify_sha
        missing = [
            r["path"] for r in self.rows if not (self.images_dir / r["path"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} OOD images missing under {images_dir}, e.g. {missing[0]}"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        from grzybobranie_ml import train_data as td

        r = self.rows[i]
        data = (self.images_dir / r["path"]).read_bytes()
        if self.verify_sha and hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError(f"sha256 mismatch for {r['path']}")
        return self.transform(td.decode(data), None), i


def calibrate_run(
    run_dir: Path,
    *,
    ood_images_dir: Path,
    out_dir: Path | None = None,
    split_manifest: Path = Path("data/splits/split_manifest.parquet"),
    checkpoint: str = "best",
    device: Any = None,
    num_workers: int | None = None,
    batch_size: int = 128,
    verify_sha: bool = True,
    ood_name: str | None = None,
    tprs: Sequence[float] = DEFAULT_TPRS,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    from grzybobranie_ml import class_merge as cm
    from grzybobranie_ml import train as tr
    from grzybobranie_ml import train_data as td

    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "eval" / "ood"
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ck = torch.load(
        run_dir / "checkpoints" / f"{checkpoint}.pt",
        map_location="cpu",
        weights_only=False,
    )
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    merge_spec = cfg["data"].get("class_merge")
    shards = td.load_shard_index(
        Path(cfg["data"]["shards_dir"]),
        Path(cfg["data"]["labels"]),
        expected_num_classes=None if merge_spec else int(cfg["data"]["num_classes"]),
    )
    merge_plan = cm.build_class_merge(shards.labels, merge_spec)
    active_labels = list(merge_plan.merged_labels) if merge_plan else list(shards.labels)
    label_map = merge_plan.index_map if merge_plan else None
    model, norm = tr.build_model(
        dict(cfg["model"], pretrained=False), len(active_labels)
    )
    state = ck["model"] if checkpoint == "best" else (ck.get("ema") or ck["model"])
    model.load_state_dict(state)
    model.to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    amp = tr._amp_dtype(cfg["train"]["amp"], device)
    tf = td.EvalTransform(
        size=int(cfg["data"]["image_size"]), mean=norm["mean"], std=norm["std"]
    )
    workers = int(
        num_workers if num_workers is not None else cfg["data"]["num_workers"]
    )

    val = tr.predict(
        model,
        tr.make_loader(
            td.ShardStream(shards.shards["val"], tf, shuffle=False, label_map=label_map),
            batch_size,
            workers,
            drop_last=False,
        ),
        device,
        amp,
    )
    rows = load_ood_rows(split_manifest)
    ds = OODImages(rows, ood_images_dir, tf, verify_sha=verify_sha)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=workers, shuffle=False)
    model.eval()
    chunks = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            if device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                chunks.append(model(x).float().cpu().numpy())
    ood_logits = np.concatenate(chunks)
    name = ood_name or f"ood-v1@{str(shards.index.get('hf_revision', ''))[:8]}"
    rep = build_report(
        val["logits"],
        val["labels"],
        ood_logits,
        labels=active_labels,
        ood_sha256=[r["sha256"] for r in rows],
        ood_name=name,
        tprs=tprs,
    )
    meta = {
        "run": run_dir.name,
        "checkpoint": f"{checkpoint}.pt",
        "checkpoint_epoch": ck.get("epoch"),
        "checkpoint_variant": ck.get("variant"),
        "hf_revision": shards.index.get("hf_revision"),
        "split_manifest": str(split_manifest),
        "ood_name": name,
        "preprocessing": "p1 EvalTransform (same as evaluate)",
        "splits_used": ["val", "ood"],
    }
    rep = {"meta": meta, **rep}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ood_report.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "manifest_fragment.json").write_text(
        json.dumps(rep["manifest_fragment"], indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "ood_report.md").write_text(report_markdown(rep, meta), encoding="utf-8")
    np.savez_compressed(
        out_dir / "logits_ood.npz",
        logits=ood_logits,
        paths=np.array([r["path"] for r in rows]),
    )
    return rep


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m grzybobranie_ml.calibrate_ood",
        description=__doc__.splitlines()[0],
    )
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument(
        "--ood-images-dir",
        type=Path,
        required=True,
        help="local copy of the HF dataset (holds images/ood-v1/...)",
    )
    ap.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("data/splits/split_manifest.parquet"),
    )
    ap.add_argument("--out", type=Path, default=None, help="default: <run>/eval/ood/")
    ap.add_argument(
        "--tpr",
        type=float,
        action="append",
        default=None,
        help="val keep rate(s) for thresholds (default 0.90 and 0.95)",
    )
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--no-verify-sha", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    import torch

    rep = calibrate_run(
        args.run,
        ood_images_dir=args.ood_images_dir,
        out_dir=args.out,
        split_manifest=args.split_manifest,
        checkpoint=args.checkpoint,
        device=torch.device(args.device) if args.device else None,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        verify_sha=not args.no_verify_sha,
        tprs=tuple(args.tpr) if args.tpr else DEFAULT_TPRS,
    )
    g = rep["gates"].get("0.95") or next(iter(rep["gates"].values()))
    print(
        f"[calibrate_ood] n_val={rep['n_val']} n_ood={rep['n_ood']} T={rep['temperature']:.4f} "
        f"AUROC={rep['auroc']:.4f} FPR@95={rep['fpr_at_95_tpr']:.4f} threshold={g['energy_threshold']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
