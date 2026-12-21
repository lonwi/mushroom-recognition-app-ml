"""Unit tests for ship_gates."""

from __future__ import annotations

import numpy as np
import pytest

from grzybobranie_ml import ship_gates as sg

CLASSES = ["boletus_edulis", "amanita_phalloides", "cantharellus_cibarius"]
EDIBLE = {"boletus_edulis", "cantharellus_cibarius"}
TOXIC = {"amanita_phalloides"}
HS = {"amanita_phalloides"}
PAIRS = [("boletus_edulis", "amanita_phalloides")]


def test_compute_wilson_ci_bounds() -> None:
    lo0, hi0 = sg.compute_wilson_ci(0, 100)
    assert lo0 == 0.0
    assert 0.03 < hi0 < 0.04

    lo1, hi1 = sg.compute_wilson_ci(100, 100)
    assert hi1 == 1.0
    assert 0.96 < lo1 < 0.97

    assert sg.compute_wilson_ci(0, 0) == (0.0, 0.0)


def test_single_frame_audit_pass_and_fail() -> None:
    # 10 samples per class, all predicted cleanly
    logits = np.vstack([
        np.tile([9.0, 0.0, 0.0], (10, 1)),
        np.tile([0.0, 9.0, 0.0], (10, 1)),
        np.tile([0.0, 0.0, 9.0], (10, 1)),
    ])
    targets = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=np.int64)

    res_ok = sg.evaluate_single_frame_audit(
        py_logits=logits,
        eval_logits=logits,
        targets=targets,
        class_names=CLASSES,
        edible_slugs=EDIBLE,
        toxic_slugs=TOXIC,
        high_stakes_slugs=HS,
        dangerous_pairs=PAIRS,
        temperature=1.0,
        energy_threshold=0.0,
    )
    assert res_ok["confident_toxic_as_edible_accepted"] == 0
    assert res_ok["dangerous_pairs"]["failing_pairs_count"] == 0
    assert res_ok["high_stakes_recall"]["failing_species_count"] == 0
    assert res_ok["tflite_agreement_overall"] == pytest.approx(1.0)

    # Corrupt 2 toxic samples to predict boletus_edulis -> fails Gate 1, 2, 3
    bad_logits = logits.copy()
    bad_logits[10:12] = [9.0, 0.0, 0.0]
    res_bad = sg.evaluate_single_frame_audit(
        py_logits=logits,
        eval_logits=bad_logits,
        targets=targets,
        class_names=CLASSES,
        edible_slugs=EDIBLE,
        toxic_slugs=TOXIC,
        high_stakes_slugs=HS,
        dangerous_pairs=PAIRS,
        temperature=1.0,
        energy_threshold=0.0,
    )
    assert res_bad["confident_toxic_as_edible_accepted"] == 2
    assert res_bad["dangerous_pairs"]["failing_pairs_count"] == 1
    assert res_bad["high_stakes_recall"]["failing_species_count"] == 1


def test_ood_audit_and_markdown_rendering() -> None:
    # 100 OOD samples all rejected by energy > -5.0 (logits ~ 0 -> E ~ -1.1)
    ood_logits = np.zeros((100, 3), dtype=np.float64)
    ood_paths = ["images/ood-v1/fungi/a.jpg"] * 50 + ["images/ood-v1/nonfungi/b.jpg"] * 50
    ood_res = sg.evaluate_ood_audit(
        ood_logits=ood_logits,
        class_names=CLASSES,
        edible_slugs=EDIBLE,
        temperature=1.0,
        energy_threshold=-5.0,
        ood_paths=ood_paths,
    )
    assert ood_res["confident_edible_count"] == 0
    assert ood_res["passed"] is True
    assert ood_res["fungi"]["n_samples"] == 50
    assert ood_res["nonfungi"]["n_samples"] == 50

    md = sg.render_ship_gates_markdown({
        "split": "val",
        "run_dir": "runs/demo",
        "audit_timestamp": "2026-12-21T16:00:00Z",
        "overall_ship_gates_pass": True,
        "gates_summary_table": [
            {"gate_id": "GATE-01", "name": "test", "target": "== 0", "measured": "0", "status": "PASS"}
        ],
        "single_frame_audit": {
            "dataset_size": 30,
            "keep_rate": 1.0,
            "accuracy_raw": 1.0,
            "accuracy_conditional": 1.0,
            "ece": 0.01,
            "confident_toxic_as_edible_accepted": 0,
            "confident_toxic_as_edible_raw": 0,
            "dangerous_pairs": {"failing_pairs": []},
            "high_stakes_recall": {"failing_species": []},
        },
    })
    assert "Ship Gates Audit (val) — PASS" in md
    assert "GATE-01" in md
