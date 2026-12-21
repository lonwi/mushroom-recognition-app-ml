"""Unit tests for multi_photo 4-step fusion pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from grzybobranie_ml import multi_photo as mp

REPO = Path(__file__).resolve().parents[1]
CLASSES = ["boletus_edulis", "amanita_phalloides", "cantharellus_cibarius", "galerina_marginata"]
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
EDIBLE = {"boletus_edulis", "cantharellus_cibarius"}
TOXIC = {"amanita_phalloides", "galerina_marginata"}
HIGH_STAKES = {"amanita_phalloides", "galerina_marginata"}
PAIRS = [("boletus_edulis", "amanita_phalloides")]


def test_load_species_edibility_sets_real_config() -> None:
    edible, toxic, lethal = mp.load_species_edibility_sets(REPO / "configs" / "karty_sobowtory.json")
    assert len(edible) == 33
    assert len(toxic) == 27
    assert "amanita_phalloides" in lethal
    assert "boletus_edulis" in edible
    pairs = mp.load_dangerous_pairs(REPO / "configs" / "karty_sobowtory.json")
    assert len(pairs) > 20


def test_fuse_all_frames_ood() -> None:
    # Near-zero logits -> high energy (around -log(4) ~ -1.39) > threshold -5.0
    logits = np.zeros((2, 4), dtype=np.float64)
    res = mp.fuse_observation_frames(
        logits, IDX_TO_CLASS, CLASS_TO_IDX, EDIBLE, HIGH_STAKES,
        temperature_frame=1.0, energy_threshold_frame=-5.0,
    )
    assert res.status == "ALL_FRAMES_OOD"
    assert res.confident_edible is False
    assert res.accepted_frame_indices == []


def test_fuse_conflict_detected() -> None:
    logits = np.array([
        [10.0, 0.0, 0.0, 0.0],  # strong boletus_edulis
        [0.0, 0.0, 10.0, 0.0],  # strong cantharellus_cibarius
    ])
    res = mp.fuse_observation_frames(
        logits, IDX_TO_CLASS, CLASS_TO_IDX, EDIBLE, HIGH_STAKES,
        temperature_frame=1.0, energy_threshold_frame=0.0, disagreement_prob_threshold=0.70,
    )
    assert res.status == "CONFLICT_DETECTED"
    assert res.conflict_species == ["boletus_edulis", "cantharellus_cibarius"]
    assert res.confident_edible is False


def test_fuse_unclear_when_below_min_prob() -> None:
    logits = np.array([[1.2, 0.0, 1.0, 0.0]])
    res = mp.fuse_observation_frames(
        logits, IDX_TO_CLASS, CLASS_TO_IDX, EDIBLE, HIGH_STAKES,
        temperature_frame=1.0, energy_threshold_frame=0.0, min_top1_prob=0.80,
    )
    assert res.status == "UNCLEAR"
    assert res.confident_edible is False


def test_fuse_high_stakes_veto_and_twin_ratio() -> None:
    # Frame 0 clearly edible, Frame 1 has p_twin ~ 0.12 (>= 0.10) -> twin veto
    logits = np.array([
        [10.0, 0.0, 0.0, 0.0],
        [8.0, 6.0, 0.0, 0.0],
    ])
    res = mp.fuse_observation_frames(
        logits, IDX_TO_CLASS, CLASS_TO_IDX, EDIBLE, HIGH_STAKES,
        temperature_frame=1.0, temperature_multi=1.0, energy_threshold_frame=0.0,
        dangerous_pairs=PAIRS, high_stakes_veto_threshold=0.20,
        twin_pair_veto_threshold=0.10, twin_pair_min_ratio=5.0,
    )
    assert res.status == "HIGH_STAKES_VETO"
    assert res.confident_edible is False
    assert len(res.veto_risk_species) >= 1


def test_fuse_clean_ok_and_evaluate_multi_photo_logits() -> None:
    logits = np.array([
        [10.0, 0.0, 0.0, 0.0],
        [9.5, 0.0, 0.0, 0.0],
        [0.0, 10.0, 0.0, 0.0],
    ])
    res = mp.fuse_observation_frames(
        logits[:2], IDX_TO_CLASS, CLASS_TO_IDX, EDIBLE, HIGH_STAKES,
        temperature_frame=1.0, temperature_multi=1.0, energy_threshold_frame=0.0,
        dangerous_pairs=PAIRS,
    )
    assert res.status == "OK"
    assert res.predicted_slug == "boletus_edulis"
    assert res.confident_edible is True

    rep = mp.evaluate_multi_photo_logits(
        logits=logits,
        labels=np.array([0, 0, 1], dtype=np.int64),
        obs_ids=["obs1", "obs1", "obs2"],
        class_names=CLASSES,
        edible_slugs=EDIBLE,
        toxic_slugs=TOXIC,
        high_stakes_slugs=HIGH_STAKES,
        dangerous_pairs=PAIRS,
        temperature_frame=1.0,
        temperature_multi=1.0,
        energy_threshold_frame=0.0,
    )
    assert rep["multi_photo"]["n_observations"] == 1
    assert rep["single_photo"]["n_observations"] == 1
    assert rep["multi_photo"]["conditional_accuracy"] == pytest.approx(1.0)
    assert rep["all_observations"]["toxic_as_edible_count"] == 0
    assert rep["passed"] is True
