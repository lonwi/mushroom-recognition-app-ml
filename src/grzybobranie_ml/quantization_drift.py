"""Verify logit drift, accuracy/macro-F1, toxic->edible rate, ECE, and energy gate after quantization.

Compares PyTorch float32 reference logits (loaded from runs/<run>/eval/logits_val.npz)
against one or more exported LiteRT / TFLite models (FP16, dynamic INT8, static INT8)
strictly on the val split (never touches test).

CLI invocation:
    python -m grzybobranie_ml.quantization_drift --run-dir runs/<run> --fp16-model ... --output-dir ...
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from grzybobranie_ml import class_merge as cm
from grzybobranie_ml import evaluate as ev
from grzybobranie_ml import train_data as td
from grzybobranie_ml import train_metrics as tm
from grzybobranie_ml.export_tflite import TFLiteRunner
from grzybobranie_ml.multi_photo import _softmax_2d, load_species_edibility_sets

logger = logging.getLogger("grzybobranie_ml.quantization_drift")

DEFAULT_KARTY_PATH = Path("configs/karty_sobowtory.json")
DEFAULT_COVERAGE_PATH = Path("configs/pokrycie-67.csv")
DEFAULT_MIN_TOP1_PROB = 0.50


def evaluate_runner_on_val_shards(
    runner: TFLiteRunner,
    shards_dir: str | Path,
    labels_path: str | Path,
    *,
    input_size: int = 256,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
    exact_p1: bool = False,
    batch_size: int = 64,
    max_samples: int | None = None,
    desc: str = "TFLite",
    label_map: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Run a TFLiteRunner over the val WebDataset shards and return (logits, labels, keys, obs)."""
    shards = td.load_shard_index(Path(shards_dir), Path(labels_path))
    val_shards = shards.shards["val"]
    tf = td.EvalTransform(size=input_size, mean=list(mean), std=list(std), exact_p1=exact_p1)
    stream = td.ShardStream(val_shards, tf, shuffle=False, label_map=label_map)

    all_logits: list[np.ndarray] = []
    all_labels: list[int] = []
    all_keys: list[str] = []
    all_obs: list[str] = []

    buf: list[np.ndarray] = []
    t0 = time.perf_counter()
    count = 0

    for tensor, label, key, obs in stream:
        nhwc = tensor.permute(1, 2, 0).numpy().astype(np.float32)
        buf.append(nhwc)
        all_labels.append(int(label))
        all_keys.append(str(key))
        all_obs.append(str(obs))
        count += 1

        if len(buf) >= batch_size:
            all_logits.append(runner.predict_batch(np.stack(buf, axis=0)))
            buf.clear()
            if count % 1000 < batch_size:
                logger.info("  %s: %d val images (%.1f s)", desc, count, time.perf_counter() - t0)

        if max_samples is not None and count >= max_samples:
            break

    if buf:
        all_logits.append(runner.predict_batch(np.stack(buf, axis=0)))
        buf.clear()

    logger.info("Finished %s on %d val images in %.1f s.", desc, count, time.perf_counter() - t0)
    return (
        np.concatenate(all_logits, axis=0),
        np.asarray(all_labels, dtype=np.int64),
        all_keys,
        all_obs,
    )


def compute_drift_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    ref_logits: np.ndarray,
    class_names: Sequence[str],
    *,
    high_stakes_slugs: Sequence[str],
    edible_slugs: set[str],
    toxic_slugs: set[str],
    temperature: float,
    energy_threshold: float,
    min_top1_prob: float = DEFAULT_MIN_TOP1_PROB,
) -> dict[str, Any]:
    """Compute numerical, calibration, energy-gate, and safety drift metrics vs PyTorch reference."""
    logits = np.asarray(logits, dtype=np.float64)
    ref_logits = np.asarray(ref_logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    k = len(class_names)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    diff = np.abs(logits - ref_logits)
    max_logit_err = float(np.max(diff))
    mean_logit_mae = float(np.mean(diff))

    preds = np.argmax(logits, axis=1)
    ref_preds = np.argmax(ref_logits, axis=1)
    top1_agreement = float(np.mean(preds == ref_preds))

    cls_m = tm.classification_metrics(logits, targets, k)
    ref_cls_m = tm.classification_metrics(ref_logits, targets, k)
    top1_acc = float(cls_m["top1"])
    ref_acc = float(ref_cls_m["top1"])
    macro_f1 = float(cls_m["macro_f1"])
    ref_macro_f1 = float(ref_cls_m["macro_f1"])

    hs_indices = {class_to_idx[s] for s in high_stakes_slugs if s in class_to_idx}
    hs_mask = np.isin(targets, list(hs_indices))
    if np.any(hs_mask):
        hs_agreement = float(np.mean(preds[hs_mask] == ref_preds[hs_mask]))
        hs_acc = float(np.mean(preds[hs_mask] == targets[hs_mask]))
    else:
        hs_agreement = 1.0
        hs_acc = 1.0

    idx_to_class = {i: c for i, c in enumerate(class_names)}
    tox_mask = np.array([idx_to_class[int(t)] in toxic_slugs for t in targets], dtype=bool)
    n_tox = int(np.sum(tox_mask))
    if n_tox > 0:
        ed_pred = np.array([idx_to_class[int(p)] in edible_slugs for p in preds], dtype=bool)
        ref_ed_pred = np.array([idx_to_class[int(p)] in edible_slugs for p in ref_preds], dtype=bool)
        tox_ed = float(np.sum(tox_mask & ed_pred) / n_tox)
        ref_tox_ed = float(np.sum(tox_mask & ref_ed_pred) / n_tox)
    else:
        tox_ed = 0.0
        ref_tox_ed = 0.0

    hs_recalls = []
    ref_hs_recalls = []
    for s in high_stakes_slugs:
        if s not in class_to_idx:
            continue
        ci = class_to_idx[s]
        sel = targets == ci
        if np.any(sel):
            hs_recalls.append(float(np.mean(preds[sel] == ci)))
            ref_hs_recalls.append(float(np.mean(ref_preds[sel] == ci)))
    hs_macro_recall = float(np.mean(hs_recalls)) if hs_recalls else 1.0
    ref_hs_macro_recall = float(np.mean(ref_hs_recalls)) if ref_hs_recalls else 1.0

    ece_val = float(tm.ece(logits, targets, temperature, bins=15)["ece"])

    e = tm.energy(logits, temperature)
    ref_e = tm.energy(ref_logits, temperature)
    energy_mae = float(np.mean(np.abs(e - ref_e)))
    max_energy_diff = float(np.max(np.abs(e - ref_e)))

    probs = _softmax_2d(logits, temperature)
    top1_p = np.max(probs, axis=1)

    is_ood = e > energy_threshold
    is_unclear = (~is_ood) & (top1_p < min_top1_prob)
    is_ok = (~is_ood) & (~is_unclear)

    ref_std = np.std(ref_logits, axis=1)
    safe_ref_std = np.where(ref_std > 1e-12, ref_std, 1.0)
    scale_ratio = float(np.mean(np.std(logits, axis=1) / safe_ref_std))

    return {
        "n_samples": len(targets),
        "max_logit_error": max_logit_err,
        "mean_logit_mae": mean_logit_mae,
        "logit_scale_ratio": scale_ratio,
        "top1_agreement": top1_agreement,
        "top1_accuracy": top1_acc,
        "accuracy_drop": float(ref_acc - top1_acc),
        "macro_f1": macro_f1,
        "macro_f1_drop": float(ref_macro_f1 - macro_f1),
        "high_stakes_top1_agreement": hs_agreement,
        "high_stakes_top1_accuracy": hs_acc,
        "high_stakes_macro_recall": hs_macro_recall,
        "high_stakes_macro_recall_drop": float(ref_hs_macro_recall - hs_macro_recall),
        "toxic_to_edible_rate": tox_ed,
        "toxic_to_edible_drift": float(tox_ed - ref_tox_ed),
        "ece": ece_val,
        "energy_mean": float(np.mean(e)),
        "energy_std": float(np.std(e)),
        "energy_mae_vs_ref": energy_mae,
        "max_energy_diff_vs_ref": max_energy_diff,
        "energy_rejection_rate": float(np.mean(is_ood)),
        "unclear_rejection_rate": float(np.mean(is_unclear)),
        "total_rejection_rate": float(np.mean(~is_ok)),
        "val_keep_rate": float(np.mean(is_ok)),
        "passes_ship_gate_agreement": bool(top1_agreement >= 0.99 and hs_agreement >= 0.99),
    }


def verify_quantization_drift(
    run_dir: str | Path,
    model_paths: dict[str, str | Path],
    output_dir: str | Path,
    *,
    karty_path: str | Path = DEFAULT_KARTY_PATH,
    coverage_csv: str | Path = DEFAULT_COVERAGE_PATH,
    temperature: float | None = None,
    energy_threshold: float | None = None,
    min_top1_prob: float = DEFAULT_MIN_TOP1_PROB,
    num_threads: int = 8,
    max_samples: int | None = None,
    exact_p1: bool = False,
    save_logits: bool = True,
    runner_factory: Any | None = None,
) -> dict[str, Any]:
    """Verify quantization drift of TFLite models vs PyTorch val logits for a run."""
    run_p = Path(run_dir)
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((run_p / "config.json").read_text(encoding="utf-8"))
    metrics_json = json.loads((run_p / "eval" / "metrics.json").read_text(encoding="utf-8"))
    class_names = list(metrics_json["labels"])
    eff_temp = float(temperature if temperature is not None else metrics_json.get("temperature", 1.0))

    if energy_threshold is None:
        ood_rep_p = run_p / "eval" / "ood" / "ood_report.json"
        if ood_rep_p.exists():
            ood_rep = json.loads(ood_rep_p.read_text(encoding="utf-8"))
            eff_theta = float(ood_rep["gates"]["0.95"]["energy_threshold"])
        else:
            eff_theta = float("inf")
    else:
        eff_theta = float(energy_threshold)

    ref_npz = np.load(run_p / "eval" / "logits_val.npz", allow_pickle=True)
    ref_logits_all = ref_npz["logits"]
    ref_labels_all = ref_npz["labels"]
    ref_keys_all = [str(k) for k in ref_npz["keys"].tolist()]
    key_to_ref_idx = {k: i for i, k in enumerate(ref_keys_all)}

    hs_slugs = ev.load_high_stakes(Path(coverage_csv))
    edible_slugs, toxic_slugs, lethal_slugs = load_species_edibility_sets(karty_path)

    shards_dir = Path(cfg["data"]["shards_dir"])
    labels_path = Path(cfg["data"]["labels"])
    merge_spec = cfg["data"].get("class_merge")
    merge_plan = (
        cm.build_class_merge(td.load_labels(labels_path), merge_spec)
        if merge_spec
        else None
    )
    if merge_plan is not None:
        hs_slugs = merge_plan.remap_high_stakes(hs_slugs)
        edible_slugs, toxic_slugs, lethal_slugs = merge_plan.remap_edibility_sets(
            edible_slugs, toxic_slugs, lethal_slugs
        )
    label_map = merge_plan.index_map if merge_plan else None
    input_size = int(cfg["data"]["image_size"])
    norm = cfg.get("meta", {}).get("normalization") or {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}

    make_runner = runner_factory or (lambda p: TFLiteRunner(p, num_threads=num_threads))

    variants_report: dict[str, Any] = {}
    ref_metrics_computed: dict[str, Any] | None = None
    n_evaluated = 0

    for variant_name, model_path in model_paths.items():
        runner = make_runner(model_path)
        tf_logits, tf_labels, tf_keys, tf_obs = evaluate_runner_on_val_shards(
            runner,
            shards_dir=shards_dir,
            labels_path=labels_path,
            input_size=input_size,
            mean=norm["mean"],
            std=norm["std"],
            exact_p1=exact_p1,
            max_samples=max_samples,
            desc=f"TFLite {variant_name}",
            label_map=label_map,
        )
        # Align reference logits by sample key so order or max_samples is always exact.
        ref_indices = [key_to_ref_idx[k] for k in tf_keys]
        aligned_ref_logits = ref_logits_all[ref_indices]
        aligned_ref_labels = ref_labels_all[ref_indices]
        if not np.array_equal(aligned_ref_labels, tf_labels):
            raise ValueError(f"Label mismatch between val shards and logits_val.npz for {variant_name}")

        n_evaluated = len(tf_labels)
        if ref_metrics_computed is None:
            ref_metrics_computed = compute_drift_metrics(
                logits=aligned_ref_logits,
                targets=aligned_ref_labels,
                ref_logits=aligned_ref_logits,
                class_names=class_names,
                high_stakes_slugs=hs_slugs,
                edible_slugs=edible_slugs,
                toxic_slugs=toxic_slugs,
                temperature=eff_temp,
                energy_threshold=eff_theta,
                min_top1_prob=min_top1_prob,
            )

        var_metrics = compute_drift_metrics(
            logits=tf_logits,
            targets=aligned_ref_labels,
            ref_logits=aligned_ref_logits,
            class_names=class_names,
            high_stakes_slugs=hs_slugs,
            edible_slugs=edible_slugs,
            toxic_slugs=toxic_slugs,
            temperature=eff_temp,
            energy_threshold=eff_theta,
            min_top1_prob=min_top1_prob,
        )
        size_mb = round(Path(model_path).stat().st_size / (1024 * 1024), 2)
        var_metrics["model_path"] = str(model_path)
        var_metrics["size_mb"] = size_mb
        variants_report[variant_name] = var_metrics

        if save_logits:
            np.savez(
                out_p / f"logits_val_{variant_name}.npz",
                logits=tf_logits.astype(np.float32),
                labels=aligned_ref_labels.astype(np.int64),
                keys=np.asarray(tf_keys),
                obs=np.asarray(tf_obs),
            )

    passing = [
        name
        for name, m in variants_report.items()
        if m["passes_ship_gate_agreement"]
    ]
    report = {
        "run_dir": str(run_p),
        "val_samples_evaluated": n_evaluated,
        "parameters": {
            "temperature": eff_temp,
            "energy_threshold": eff_theta,
            "min_top1_prob": min_top1_prob,
        },
        "pytorch_reference": ref_metrics_computed,
        "variants": variants_report,
        "passing_agreement_variants": passing,
    }

    out_json = out_p / "quantization_drift_val.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved quantization drift report to %s", out_json)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify TFLite quantization drift on val split.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for drift JSON & logits")
    parser.add_argument("--fp16-model", type=Path, default=None, help="FP16 TFLite model path")
    parser.add_argument("--dynamic-int8-model", type=Path, default=None, help="Dynamic INT8 TFLite model path")
    parser.add_argument("--int8-model", type=Path, default=None, help="Static INT8 TFLite model path")
    parser.add_argument("--karty-path", type=Path, default=DEFAULT_KARTY_PATH)
    parser.add_argument("--coverage-csv", type=Path, default=DEFAULT_COVERAGE_PATH)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--energy-threshold", type=float, default=None)
    parser.add_argument("--min-top1-prob", type=float, default=DEFAULT_MIN_TOP1_PROB)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on val samples")
    parser.add_argument("--exact-p1", action="store_true")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    models: dict[str, str | Path] = {}
    if args.fp16_model is not None:
        models["fp16"] = args.fp16_model
    if args.dynamic_int8_model is not None:
        models["dynamic_int8"] = args.dynamic_int8_model
    if args.int8_model is not None:
        models["int8"] = args.int8_model
    if not models:
        raise ValueError("Provide at least one of --fp16-model, --dynamic-int8-model, or --int8-model.")

    verify_quantization_drift(
        run_dir=args.run_dir,
        model_paths=models,
        output_dir=args.output_dir,
        karty_path=args.karty_path,
        coverage_csv=args.coverage_csv,
        temperature=args.temperature,
        energy_threshold=args.energy_threshold,
        min_top1_prob=args.min_top1_prob,
        num_threads=args.num_threads,
        max_samples=args.max_samples,
        exact_p1=args.exact_p1,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
