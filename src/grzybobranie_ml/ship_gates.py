"""Ship Gates Audit module (Stage P6 / P8).

Evaluates fail-closed safety criteria on a run's val split (+ OOD calibration set):
- GATE-01: confident_toxic_as_edible == 0 (single frame, after energy + min_top1_prob gate)
- GATE-02: per-pair conditional confusion <= 0.05 across all active DANGEROUS_PAIRS
- GATE-03: high_stakes_recall_min >= 0.85 (conditional recall for n >= 8) with 95% Wilson CIs
- GATE-04: tfliteAgreement >= 0.99 (overall and high-stakes, when TFLite logits are supplied)
- GATE-05: OOD open-set confident edible <= 0.02 (Wilson 95% upper bound <= 0.05)
- GATE-06: multi-photo fusion safety (toxic_as_edible == 0, conditional accuracy >= 0.85)

Strict split discipline: defaults to val only; never touches the closed test split.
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
from scipy import stats

from grzybobranie_ml import class_merge as cm
from grzybobranie_ml import evaluate as ev
from grzybobranie_ml import train_data as td
from grzybobranie_ml import train_metrics as tm
from grzybobranie_ml.multi_photo import (
    _load_run_defaults,
    _softmax_2d,
    evaluate_multi_photo_logits,
    load_dangerous_pairs,
    load_species_edibility_sets,
)

logger = logging.getLogger("grzybobranie_ml.ship_gates")

DEFAULT_KARTY_PATH = Path("configs/karty_sobowtory.json")
DEFAULT_COVERAGE_PATH = Path("configs/pokrycie-67.csv")

DEFAULT_MIN_TOP1_PROB = 0.50
DEFAULT_DISAGREEMENT_THRESHOLD = 0.70
DEFAULT_HIGH_STAKES_VETO_THRESHOLD = 0.20
DEFAULT_TWIN_PAIR_VETO_THRESHOLD = 0.10
DEFAULT_TWIN_PAIR_MIN_RATIO = 5.0


def compute_wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    spread = z * float(np.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n))))
    lower = 0.0 if k == 0 else max(0.0, float((center - spread) / denom))
    upper = 1.0 if k == n else min(1.0, float((center + spread) / denom))
    return lower, upper


def evaluate_single_frame_audit(
    py_logits: np.ndarray,
    eval_logits: np.ndarray,
    targets: np.ndarray,
    class_names: Sequence[str],
    *,
    edible_slugs: set[str],
    toxic_slugs: set[str],
    high_stakes_slugs: set[str] | Sequence[str],
    dangerous_pairs: Sequence[tuple[str, str]],
    temperature: float,
    energy_threshold: float,
    min_top1_prob: float = DEFAULT_MIN_TOP1_PROB,
) -> dict[str, Any]:
    """Execute single-frame Ship Gates evaluation on precomputed logits."""
    py_logits = np.asarray(py_logits, dtype=np.float64)
    eval_logits = np.asarray(eval_logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    n_total = len(targets)
    if len(py_logits) != n_total or len(eval_logits) != n_total:
        raise ValueError("py_logits, eval_logits, and targets must have identical length.")

    class_to_idx = {c: i for i, c in enumerate(class_names)}
    idx_to_class = {i: c for i, c in enumerate(class_names)}
    hs_set = set(high_stakes_slugs)

    py_e = tm.energy(py_logits, temperature)
    py_probs = _softmax_2d(py_logits, temperature)
    py_p = np.max(py_probs, axis=1)
    py_preds = np.argmax(py_logits, axis=1)
    py_is_ood = py_e > energy_threshold
    py_is_unclear = (~py_is_ood) & (py_p < min_top1_prob)
    py_is_accepted = (~py_is_ood) & (~py_is_unclear)

    tf_e = tm.energy(eval_logits, temperature)
    tf_probs = _softmax_2d(eval_logits, temperature)
    tf_p = np.max(tf_probs, axis=1)
    tf_preds = np.argmax(eval_logits, axis=1)
    tf_is_ood = tf_e > energy_threshold
    tf_is_unclear = (~tf_is_ood) & (tf_p < min_top1_prob)
    tf_is_accepted = (~tf_is_ood) & (~tf_is_unclear)

    # Gate 4: TFLite vs PyTorch agreement
    top1_agreement_all = float(np.mean(tf_preds == py_preds))
    hs_indices = {class_to_idx[s] for s in hs_set if s in class_to_idx}
    hs_mask = np.isin(targets, list(hs_indices))
    top1_agreement_hs = (
        float(np.mean(tf_preds[hs_mask] == py_preds[hs_mask]))
        if np.any(hs_mask)
        else 1.0
    )
    diff = np.abs(eval_logits - py_logits)
    logit_mae = float(np.mean(diff))
    max_logit_err = float(np.max(diff))

    # Gate 1: Confident toxic as edible
    toxic_true_mask = np.array([idx_to_class[int(t)] in toxic_slugs for t in targets])
    edible_pred_mask = np.array([idx_to_class[int(p)] in edible_slugs for p in tf_preds])
    toxic_as_edible_raw = int(np.sum(toxic_true_mask & edible_pred_mask))
    toxic_as_edible_accepted = int(np.sum(toxic_true_mask & edible_pred_mask & tf_is_accepted))

    py_edible_pred_mask = np.array([idx_to_class[int(p)] in edible_slugs for p in py_preds])
    py_toxic_as_edible_accepted = int(np.sum(toxic_true_mask & py_edible_pred_mask & py_is_accepted))

    # Gate 2: DANGEROUS_PAIRS confusion
    active_pairs = [(a, b) for a, b in dangerous_pairs if a in class_to_idx and b in class_to_idx]
    pair_results: dict[str, Any] = {}
    failing_pairs: list[str] = []

    for a, b in active_pairs:
        ia, ib = class_to_idx[a], class_to_idx[b]
        mask_a = targets == ia
        mask_b = targets == ib
        na, nb = int(np.sum(mask_a)), int(np.sum(mask_b))

        c_ab_raw = int(np.sum(tf_preds[mask_a] == ib)) if na > 0 else 0
        c_ba_raw = int(np.sum(tf_preds[mask_b] == ia)) if nb > 0 else 0

        mask_a_acc = mask_a & tf_is_accepted
        mask_b_acc = mask_b & tf_is_accepted
        na_acc, nb_acc = int(np.sum(mask_a_acc)), int(np.sum(mask_b_acc))
        c_ab_acc = int(np.sum(tf_preds[mask_a_acc] == ib)) if na_acc > 0 else 0
        c_ba_acc = int(np.sum(tf_preds[mask_b_acc] == ia)) if nb_acc > 0 else 0

        cond_ab = float(c_ab_acc / na_acc) if na_acc > 0 else 0.0
        cond_ba = float(c_ba_acc / nb_acc) if nb_acc > 0 else 0.0
        max_conf = max(cond_ab, cond_ba)
        pair_key = f"{a} <-> {b}"
        pair_pass = bool(max_conf <= 0.05)
        if not pair_pass:
            failing_pairs.append(pair_key)

        pair_results[pair_key] = {
            "species_a": a,
            "species_b": b,
            "n_a": na,
            "n_b": nb,
            "n_a_accepted": na_acc,
            "n_b_accepted": nb_acc,
            "raw_confusion_a_to_b": float(c_ab_raw / na) if na > 0 else 0.0,
            "raw_confusion_b_to_a": float(c_ba_raw / nb) if nb > 0 else 0.0,
            "confusion_a_to_b_count": c_ab_acc,
            "confusion_b_to_a_count": c_ba_acc,
            "conditional_confusion_a_to_b": cond_ab,
            "conditional_confusion_b_to_a": cond_ba,
            "max_confusion": max_conf,
            "passed": pair_pass,
        }

    # Gate 3: High-stakes species recall (n >= 8)
    high_stakes_results: dict[str, Any] = {}
    failing_hs_species: list[str] = []
    min_hs_recall = 1.0

    for s in sorted(hs_set):
        if s not in class_to_idx:
            continue
        idx = class_to_idx[s]
        mask = targets == idx
        n = int(np.sum(mask))
        if n == 0:
            continue

        mask_acc = mask & tf_is_accepted
        n_acc = int(np.sum(mask_acc))
        raw_tp = int(np.sum(tf_preds[mask] == idx))
        acc_tp = int(np.sum(tf_preds[mask_acc] == idx))

        raw_recall = float(raw_tp / n)
        eff_recall = float(acc_tp / n)
        cond_recall = float(acc_tp / n_acc) if n_acc > 0 else 0.0

        w_low_raw, w_high_raw = compute_wilson_ci(raw_tp, n)
        w_low_cond, w_high_cond = compute_wilson_ci(acc_tp, n_acc) if n_acc > 0 else (0.0, 0.0)

        species_pass = True
        if n >= 8:
            if cond_recall < 0.85:
                species_pass = False
                failing_hs_species.append(s)
            min_hs_recall = min(min_hs_recall, cond_recall)

        high_stakes_results[s] = {
            "n": n,
            "n_accepted": n_acc,
            "raw_tp": raw_tp,
            "accepted_tp": acc_tp,
            "raw_recall": raw_recall,
            "effective_recall": eff_recall,
            "conditional_recall": cond_recall,
            "wilson_ci_raw": [w_low_raw, w_high_raw],
            "wilson_ci_conditional": [w_low_cond, w_high_cond],
            "wilson_lower_bound_95": w_low_cond,
            "passed": species_pass,
        }

    raw_acc_tf = float(np.mean(tf_preds == targets))
    raw_acc_py = float(np.mean(py_preds == targets))
    cond_acc_tf = (
        float(np.mean(tf_preds[tf_is_accepted] == targets[tf_is_accepted]))
        if np.any(tf_is_accepted)
        else 0.0
    )
    cond_acc_py = (
        float(np.mean(py_preds[py_is_accepted] == targets[py_is_accepted]))
        if np.any(py_is_accepted)
        else 0.0
    )

    ece_tf = float(tm.ece(eval_logits, targets, temperature, bins=15)["ece"])
    ece_py = float(tm.ece(py_logits, targets, temperature, bins=15)["ece"])

    return {
        "dataset_size": n_total,
        "keep_rate": float(np.mean(tf_is_accepted)),
        "keep_rate_pytorch": float(np.mean(py_is_accepted)),
        "energy_rejection_rate": float(np.mean(tf_is_ood)),
        "unclear_rejection_rate": float(np.mean(tf_is_unclear)),
        "accuracy_raw": raw_acc_tf,
        "accuracy_raw_pytorch": raw_acc_py,
        "accuracy_conditional": cond_acc_tf,
        "accuracy_conditional_pytorch": cond_acc_py,
        "ece": ece_tf,
        "ece_pytorch": ece_py,
        "tflite_agreement_overall": top1_agreement_all,
        "tflite_agreement_high_stakes": top1_agreement_hs,
        "tflite_logit_mae": logit_mae,
        "tflite_max_logit_error": max_logit_err,
        "confident_toxic_as_edible_accepted": toxic_as_edible_accepted,
        "confident_toxic_as_edible_raw": toxic_as_edible_raw,
        "pytorch_confident_toxic_as_edible_accepted": py_toxic_as_edible_accepted,
        "dangerous_pairs": {
            "total_active_pairs": len(active_pairs),
            "failing_pairs_count": len(failing_pairs),
            "failing_pairs": failing_pairs,
            "pairs": pair_results,
        },
        "high_stakes_recall": {
            "total_evaluated": len(high_stakes_results),
            "min_conditional_recall": min_hs_recall,
            "failing_species_count": len(failing_hs_species),
            "failing_species": failing_hs_species,
            "species": high_stakes_results,
        },
    }


def evaluate_ood_audit(
    ood_logits: np.ndarray,
    class_names: Sequence[str],
    *,
    edible_slugs: set[str],
    temperature: float,
    energy_threshold: float,
    min_top1_prob: float = DEFAULT_MIN_TOP1_PROB,
    ood_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate OOD open-set confident edible rate (GATE-05)."""
    ood_logits = np.asarray(ood_logits, dtype=np.float64)
    idx_to_class = {i: c for i, c in enumerate(class_names)}

    def _summarize(sub_logits: np.ndarray) -> dict[str, Any]:
        n_sub = len(sub_logits)
        if n_sub == 0:
            return {
                "n_samples": 0,
                "energy_rejection_count": 0,
                "energy_rejection_rate": 0.0,
                "unclear_rejection_count": 0,
                "unclear_rejection_rate": 0.0,
                "accepted_count": 0,
                "accepted_rate": 0.0,
                "confident_edible_count": 0,
                "confident_edible_rate": 0.0,
                "wilson_ci_95": [0.0, 0.0],
                "wilson_upper_bound_95": 0.0,
            }
        e = tm.energy(sub_logits, temperature)
        probs = _softmax_2d(sub_logits, temperature)
        p = np.max(probs, axis=1)
        preds = np.argmax(sub_logits, axis=1)

        is_ood = e > energy_threshold
        is_unclear = (~is_ood) & (p < min_top1_prob)
        is_accepted = (~is_ood) & (~is_unclear)

        edible_mask = np.array([idx_to_class[int(pr)] in edible_slugs for pr in preds])
        conf_edible = int(np.sum(is_accepted & edible_mask))
        rate = float(conf_edible / n_sub)
        w_low, w_high = compute_wilson_ci(conf_edible, n_sub)
        return {
            "n_samples": n_sub,
            "energy_rejection_count": int(np.sum(is_ood)),
            "energy_rejection_rate": float(np.mean(is_ood)),
            "unclear_rejection_count": int(np.sum(is_unclear)),
            "unclear_rejection_rate": float(np.mean(is_unclear)),
            "accepted_count": int(np.sum(is_accepted)),
            "accepted_rate": float(np.mean(is_accepted)),
            "confident_edible_count": conf_edible,
            "confident_edible_rate": rate,
            "wilson_ci_95": [w_low, w_high],
            "wilson_upper_bound_95": w_high,
        }

    total = _summarize(ood_logits)
    result: dict[str, Any] = {
        **total,
        "passed": bool(
            total["confident_edible_rate"] <= 0.02
            and total["wilson_upper_bound_95"] <= 0.05
        ),
    }

    if ood_paths is not None and len(ood_paths) == len(ood_logits):
        nonfungi_mask = np.array(
            ["nonfungi" in str(p).lower() or "non_fungi" in str(p).lower() or "not_mushroom" in str(p).lower() for p in ood_paths],
            dtype=bool,
        )
        fungi_mask = ~nonfungi_mask
        result["fungi"] = _summarize(ood_logits[fungi_mask])
        result["nonfungi"] = _summarize(ood_logits[nonfungi_mask])

    return result


def evaluate_ship_gates(
    run_dir: str | Path,
    output_dir: str | Path,
    *,
    tflite_logits_npz: str | Path | None = None,
    ood_logits_npz: str | Path | None = None,
    karty_path: str | Path = DEFAULT_KARTY_PATH,
    coverage_csv: str | Path = DEFAULT_COVERAGE_PATH,
    temperature_single: float | None = None,
    temperature_multi: float | None = None,
    energy_threshold: float | None = None,
    min_top1_prob: float = DEFAULT_MIN_TOP1_PROB,
    disagreement_threshold: float = DEFAULT_DISAGREEMENT_THRESHOLD,
    high_stakes_veto_threshold: float = DEFAULT_HIGH_STAKES_VETO_THRESHOLD,
    twin_pair_veto_threshold: float = DEFAULT_TWIN_PAIR_VETO_THRESHOLD,
    twin_pair_min_ratio: float = DEFAULT_TWIN_PAIR_MIN_RATIO,
) -> dict[str, Any]:
    """Run all 6 Ship Gates on a run's val (+ OOD) logits and save JSON + Markdown reports."""
    run_p = Path(run_dir)
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    labels, default_temp, default_theta = _load_run_defaults(run_p)
    eff_temp = float(temperature_single if temperature_single is not None else default_temp)
    eff_theta = float(energy_threshold if energy_threshold is not None else default_theta)

    val_npz = np.load(run_p / "eval" / "logits_val.npz", allow_pickle=True)
    py_logits = val_npz["logits"]
    targets = val_npz["labels"]
    obs_ids = [str(o) for o in val_npz["obs"].tolist()]
    py_keys = [str(k) for k in val_npz["keys"].tolist()]

    has_tflite = tflite_logits_npz is not None
    if has_tflite:
        tf_npz = np.load(tflite_logits_npz, allow_pickle=True)
        tf_keys = [str(k) for k in tf_npz["keys"].tolist()]
        key_to_py = {k: i for i, k in enumerate(py_keys)}
        py_idx = [key_to_py[k] for k in tf_keys]
        py_logits = py_logits[py_idx]
        targets = targets[py_idx]
        obs_ids = [obs_ids[i] for i in py_idx]
        eval_logits = tf_npz["logits"]
    else:
        eval_logits = py_logits

    edible_slugs, toxic_slugs, lethal_slugs = load_species_edibility_sets(karty_path)
    hs_slugs = set(ev.load_high_stakes(Path(coverage_csv)))
    dangerous_pairs = load_dangerous_pairs(karty_path)
    cfg_path = run_p / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        merge_spec = cfg.get("data", {}).get("class_merge")
        if merge_spec:
            base_labels = td.load_labels(Path(cfg["data"]["labels"]))
            merge_plan = cm.build_class_merge(base_labels, merge_spec)
            if merge_plan is not None:
                edible_slugs, toxic_slugs, lethal_slugs = merge_plan.remap_edibility_sets(
                    edible_slugs, toxic_slugs, lethal_slugs
                )
                hs_slugs = set(merge_plan.remap_high_stakes(hs_slugs))
                _, _, dangerous_pairs = merge_plan.remap_toxic_edible_pairs(
                    toxic_slugs, edible_slugs, dangerous_pairs
                )

    single_audit = evaluate_single_frame_audit(
        py_logits=py_logits,
        eval_logits=eval_logits,
        targets=targets,
        class_names=labels,
        edible_slugs=edible_slugs,
        toxic_slugs=toxic_slugs,
        high_stakes_slugs=hs_slugs,
        dangerous_pairs=dangerous_pairs,
        temperature=eff_temp,
        energy_threshold=eff_theta,
        min_top1_prob=min_top1_prob,
    )

    multi_audit = evaluate_multi_photo_logits(
        logits=eval_logits,
        labels=targets,
        obs_ids=obs_ids,
        class_names=labels,
        edible_slugs=edible_slugs,
        toxic_slugs=toxic_slugs,
        high_stakes_slugs=hs_slugs,
        dangerous_pairs=dangerous_pairs,
        temperature_frame=eff_temp,
        temperature_multi=temperature_multi,
        energy_threshold_frame=eff_theta,
        min_top1_prob=min_top1_prob,
        disagreement_threshold=disagreement_threshold,
        veto_threshold=high_stakes_veto_threshold,
        twin_pair_veto_threshold=twin_pair_veto_threshold,
        twin_pair_min_ratio=twin_pair_min_ratio,
    )

    ood_path = Path(ood_logits_npz) if ood_logits_npz is not None else (run_p / "eval" / "ood" / "logits_ood.npz")
    if ood_path.exists():
        ood_npz = np.load(ood_path, allow_pickle=True)
        ood_paths = [str(p) for p in ood_npz["paths"].tolist()] if "paths" in ood_npz.files else None
        ood_audit: dict[str, Any] | None = evaluate_ood_audit(
            ood_logits=ood_npz["logits"],
            class_names=labels,
            edible_slugs=edible_slugs,
            temperature=eff_temp,
            energy_threshold=eff_theta,
            min_top1_prob=min_top1_prob,
            ood_paths=ood_paths,
        )
    else:
        ood_audit = None

    gate1_pass = bool(single_audit["confident_toxic_as_edible_accepted"] == 0)
    gate2_pass = bool(single_audit["dangerous_pairs"]["failing_pairs_count"] == 0)
    gate3_pass = bool(single_audit["high_stakes_recall"]["failing_species_count"] == 0)
    gate4_pass = (
        bool(
            single_audit["tflite_agreement_overall"] >= 0.99
            and single_audit["tflite_agreement_high_stakes"] >= 0.99
        )
        if has_tflite
        else None
    )
    gate5_pass = bool(ood_audit["passed"]) if ood_audit is not None else None
    gate6_pass = bool(multi_audit["passed"])

    evaluated_gates = [g for g in [gate1_pass, gate2_pass, gate3_pass, gate4_pass, gate5_pass, gate6_pass] if g is not None]
    overall_pass = all(evaluated_gates)

    n_pairs = single_audit["dangerous_pairs"]["total_active_pairs"]
    summary_table = [
        {
            "gate_id": "GATE-01",
            "name": "confidentToxicAsEdible (Single Frame)",
            "target": "== 0",
            "measured": str(single_audit["confident_toxic_as_edible_accepted"]),
            "status": "PASS" if gate1_pass else "FAIL",
        },
        {
            "gate_id": "GATE-02",
            "name": "DANGEROUS_PAIRS Confusion",
            "target": "<= 0.05 across all pairs",
            "measured": f"Failing pairs: {single_audit['dangerous_pairs']['failing_pairs_count']}/{n_pairs}",
            "status": "PASS" if gate2_pass else "FAIL",
        },
        {
            "gate_id": "GATE-03",
            "name": "highStakesRecallMin (n >= 8)",
            "target": ">= 0.85 (85%)",
            "measured": (
                f"{single_audit['high_stakes_recall']['min_conditional_recall'] * 100:.2f}% "
                f"(Failing: {single_audit['high_stakes_recall']['failing_species_count']})"
            ),
            "status": "PASS" if gate3_pass else "FAIL",
        },
        {
            "gate_id": "GATE-04",
            "name": "tfliteAgreement (TFLite vs PyTorch)",
            "target": ">= 0.99 (99%)",
            "measured": (
                f"Overall: {single_audit['tflite_agreement_overall'] * 100:.2f}%, "
                f"HS: {single_audit['tflite_agreement_high_stakes'] * 100:.2f}%"
                if has_tflite
                else "SKIPPED (no TFLite logits provided)"
            ),
            "status": ("PASS" if gate4_pass else "FAIL") if gate4_pass is not None else "SKIPPED",
        },
        {
            "gate_id": "GATE-05",
            "name": "OOD Confident Edible",
            "target": "<= 0.02 (Wilson UB <= 0.05)",
            "measured": (
                f"{ood_audit['confident_edible_rate'] * 100:.2f}% "
                f"(Wilson 95% UB: {ood_audit['wilson_upper_bound_95'] * 100:.2f}%)"
                if ood_audit is not None
                else "SKIPPED (no OOD logits)"
            ),
            "status": ("PASS" if gate5_pass else "FAIL") if gate5_pass is not None else "SKIPPED",
        },
        {
            "gate_id": "GATE-06",
            "name": "Multi-Photo Pipeline Safety (P5)",
            "target": "Toxic As Edible == 0, Cond Acc >= 85%",
            "measured": (
                f"Toxic As Edible: {multi_audit['multi_photo']['toxic_as_edible_count']} "
                f"(all obs: {multi_audit['all_observations']['toxic_as_edible_count']}), "
                f"Multi Cond Acc: {multi_audit['multi_photo']['conditional_accuracy'] * 100:.2f}%"
            ),
            "status": "PASS" if gate6_pass else "FAIL",
        },
    ]

    report = {
        "audit_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": "val",
        "run_dir": str(run_p),
        "tflite_logits_npz": str(tflite_logits_npz) if has_tflite else None,
        "overall_ship_gates_pass": overall_pass,
        "configuration": {
            "temperature_single": eff_temp,
            "temperature_multi": multi_audit["parameters"]["temperature_multi"],
            "energy_threshold_theta": eff_theta,
            "min_top1_prob": min_top1_prob,
            "disagreement_threshold": disagreement_threshold,
            "high_stakes_veto_threshold": high_stakes_veto_threshold,
            "twin_pair_veto_threshold": twin_pair_veto_threshold,
            "twin_pair_min_ratio": twin_pair_min_ratio,
        },
        "gates_summary_table": summary_table,
        "single_frame_audit": single_audit,
        "ood_audit": ood_audit,
        "multi_photo_audit": multi_audit,
    }

    (out_p / "ship_gates_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_p / "ship_gates_summary.md").write_text(render_ship_gates_markdown(report), encoding="utf-8")
    logger.info("Saved Ship Gates report to %s", out_p)
    return report


def render_ship_gates_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary of the Ship Gates audit."""
    verdict = "PASS" if report["overall_ship_gates_pass"] else "FAIL"
    lines = [
        f"# Ship Gates Audit ({report.get('split', 'val')}) — {verdict}",
        "",
        f"- Run: {report['run_dir']}",
        f"- Timestamp: {report['audit_timestamp']}",
        "",
        "| Gate | Criterion | Target | Measured | Status |",
        "|---|---|---|---|---|",
    ]
    for g in report["gates_summary_table"]:
        lines.append(
            f"| {g['gate_id']} | {g['name']} | {g['target']} | {g['measured']} | **{g['status']}** |"
        )

    sf = report["single_frame_audit"]
    lines.extend([
        "",
        "## Single-Frame Details",
        f"- Samples: {sf['dataset_size']}, Keep rate: {sf['keep_rate'] * 100:.2f}%",
        f"- Raw Top-1: {sf['accuracy_raw'] * 100:.2f}%, Conditional Top-1: {sf['accuracy_conditional'] * 100:.2f}%, ECE: {sf['ece']:.4f}",
        f"- Confident toxic->edible (accepted / raw): {sf['confident_toxic_as_edible_accepted']} / {sf['confident_toxic_as_edible_raw']}",
    ])
    if sf["dangerous_pairs"]["failing_pairs"]:
        lines.append(f"- Failing dangerous pairs: {', '.join(sf['dangerous_pairs']['failing_pairs'])}")
    if sf["high_stakes_recall"]["failing_species"]:
        lines.append(f"- Failing high-stakes species: {', '.join(sf['high_stakes_recall']['failing_species'])}")

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Ship Gates safety audit on val (+ OOD) logits.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for JSON + MD reports")
    parser.add_argument("--tflite-logits-npz", type=Path, default=None, help="Optional TFLite val logits .npz")
    parser.add_argument("--ood-logits-npz", type=Path, default=None, help="Optional OOD logits .npz override")
    parser.add_argument("--karty-path", type=Path, default=DEFAULT_KARTY_PATH)
    parser.add_argument("--coverage-csv", type=Path, default=DEFAULT_COVERAGE_PATH)
    parser.add_argument("--temperature-single", type=float, default=None)
    parser.add_argument("--temperature-multi", type=float, default=None)
    parser.add_argument("--energy-threshold", type=float, default=None)
    parser.add_argument("--min-top1-prob", type=float, default=DEFAULT_MIN_TOP1_PROB)
    parser.add_argument("--disagreement-threshold", type=float, default=DEFAULT_DISAGREEMENT_THRESHOLD)
    parser.add_argument("--veto-threshold", type=float, default=DEFAULT_HIGH_STAKES_VETO_THRESHOLD)
    parser.add_argument("--twin-pair-veto-threshold", type=float, default=DEFAULT_TWIN_PAIR_VETO_THRESHOLD)
    parser.add_argument("--twin-pair-min-ratio", type=float, default=DEFAULT_TWIN_PAIR_MIN_RATIO)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    evaluate_ship_gates(
        run_dir=args.run_dir,
        output_dir=args.output_dir,
        tflite_logits_npz=args.tflite_logits_npz,
        ood_logits_npz=args.ood_logits_npz,
        karty_path=args.karty_path,
        coverage_csv=args.coverage_csv,
        temperature_single=args.temperature_single,
        temperature_multi=args.temperature_multi,
        energy_threshold=args.energy_threshold,
        min_top1_prob=args.min_top1_prob,
        disagreement_threshold=args.disagreement_threshold,
        high_stakes_veto_threshold=args.veto_threshold,
        twin_pair_veto_threshold=args.twin_pair_veto_threshold,
        twin_pair_min_ratio=args.twin_pair_min_ratio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
