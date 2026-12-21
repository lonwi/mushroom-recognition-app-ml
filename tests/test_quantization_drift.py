"""Unit tests for quantization_drift."""

from __future__ import annotations

import numpy as np
import pytest

from grzybobranie_ml import quantization_drift as qd


def test_compute_drift_metrics_exact_and_drifted() -> None:
    classes = ["boletus_edulis", "amanita_phalloides", "cantharellus_cibarius"]
    edible = {"boletus_edulis", "cantharellus_cibarius"}
    toxic = {"amanita_phalloides"}

    ref_logits = np.array([
        [8.0, 0.0, 0.0],
        [0.0, 8.0, 0.0],
        [0.0, 0.0, 8.0],
        [0.0, 7.5, 0.5],
    ], dtype=np.float64)
    targets = np.array([0, 1, 2, 1], dtype=np.int64)

    # Identical logits -> 100% agreement, 0 drift
    m_same = qd.compute_drift_metrics(
        logits=ref_logits,
        targets=targets,
        ref_logits=ref_logits,
        class_names=classes,
        high_stakes_slugs=["amanita_phalloides"],
        edible_slugs=edible,
        toxic_slugs=toxic,
        temperature=1.0,
        energy_threshold=0.0,
    )
    assert m_same["top1_agreement"] == pytest.approx(1.0)
    assert m_same["accuracy_drop"] == pytest.approx(0.0)
    assert m_same["macro_f1_drop"] == pytest.approx(0.0)
    assert m_same["toxic_to_edible_drift"] == pytest.approx(0.0)
    assert m_same["passes_ship_gate_agreement"] is True

    # Flip one toxic prediction to edible -> agreement drops to 0.75, fails gate
    bad_logits = ref_logits.copy()
    bad_logits[3] = [8.0, 0.0, 0.0]
    m_bad = qd.compute_drift_metrics(
        logits=bad_logits,
        targets=targets,
        ref_logits=ref_logits,
        class_names=classes,
        high_stakes_slugs=["amanita_phalloides"],
        edible_slugs=edible,
        toxic_slugs=toxic,
        temperature=1.0,
        energy_threshold=0.0,
    )
    assert m_bad["top1_agreement"] == pytest.approx(0.75)
    assert m_bad["toxic_to_edible_drift"] > 0.0
    assert m_bad["passes_ship_gate_agreement"] is False
