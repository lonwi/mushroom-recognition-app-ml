"""Multi-photo 4-step fusion pipeline with High-Stakes Safety Veto.

Ported from P5 multi-photo fusion and adapted to main's logits_val.npz
(logits, labels, obs) and configs/karty_sobowtory.json:
1. Per-frame OOD filter: reject frames with E(x_i) > energy_threshold_frame.
2. Disagreement check: if >= 2 accepted frames predict different species with
   p_top1 >= disagreement_prob_threshold, return CONFLICT_DETECTED.
3. Logit averaging + calibration: bar_z = mean(z_accepted), apply
   temperature_multi (or temperature_frame for a single accepted frame),
   gate on energy_threshold_fused (OOD) and min_top1_prob (UNCLEAR).
4. High-Stakes Safety Veto: if the fused prediction is edible, reject with
   HIGH_STAKES_VETO whenever any checked frame has p_high_stakes >= 0.20,
   or any direct toxic twin from dangerous_pairs has p_twin >= 0.10 or
   p_edible < 5.0 * p_twin (on accepted frames or fused probabilities).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grzybobranie_ml import class_merge as cm
from grzybobranie_ml import evaluate as ev
from grzybobranie_ml import train_data as td
from grzybobranie_ml import train_metrics as tm

logger = logging.getLogger("grzybobranie_ml.multi_photo")

DEFAULT_KARTY_PATH = Path("configs/karty_sobowtory.json")
DEFAULT_COVERAGE_PATH = Path("configs/pokrycie-67.csv")


def _softmax_2d(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


@dataclass
class FramePrediction:
    """Prediction summary for a single frame of an observation."""

    frame_idx: int
    energy: float
    is_ood: bool
    top1_idx: int
    top1_slug: str
    top1_prob: float
    high_stakes_probs: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MultiPhotoResult:
    """Outcome of the 4-step multi-photo fusion pipeline."""

    status: str  # OK, HIGH_STAKES_VETO, CONFLICT_DETECTED, ALL_FRAMES_OOD, OOD, UNCLEAR
    predicted_slug: str | None
    predicted_idx: int | None
    confidence: float
    energy: float
    is_edible: bool
    confident_edible: bool
    accepted_frame_indices: list[int]
    rejected_frame_indices: list[int]
    total_frames: int
    frame_predictions: list[FramePrediction]
    conflict_species: list[str] = field(default_factory=list)
    veto_risk_species: list[dict[str, Any]] = field(default_factory=list)
    fused_probabilities: list[float] | None = None
    fused_logits: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "status": self.status,
            "predicted_slug": self.predicted_slug,
            "predicted_idx": self.predicted_idx,
            "confidence": float(self.confidence),
            "energy": float(self.energy),
            "is_edible": bool(self.is_edible),
            "confident_edible": bool(self.confident_edible),
            "accepted_frame_indices": list(self.accepted_frame_indices),
            "rejected_frame_indices": list(self.rejected_frame_indices),
            "total_frames": int(self.total_frames),
            "frame_predictions": [fp.to_dict() for fp in self.frame_predictions],
            "conflict_species": list(self.conflict_species),
            "veto_risk_species": list(self.veto_risk_species),
        }
        if self.fused_probabilities is not None:
            d["fused_probabilities"] = [float(p) for p in self.fused_probabilities]
        if self.fused_logits is not None:
            d["fused_logits"] = [float(z) for z in self.fused_logits]
        return d


def load_species_edibility_sets(
    karty_path: str | Path = DEFAULT_KARTY_PATH,
) -> tuple[set[str], set[str], list[str]]:
    """Load edible, toxic/deadly, and lethal species slugs from karty_sobowtory.json."""
    karty_p = Path(karty_path)
    if not karty_p.exists():
        raise FileNotFoundError(f"Species cards configuration not found at: {karty_p}")

    edible_slugs: set[str] = set()
    toxic_or_deadly_slugs: set[str] = set()
    lethal_slugs: list[str] = []

    karty_data = json.loads(karty_p.read_text(encoding="utf-8"))
    for c in karty_data.get("karty", []):
        st = str(c.get("status_jadalnosci", "")).lower()
        slug = c.get("slug")
        if not slug:
            continue
        if st == "jadalny":
            edible_slugs.add(slug)
        if st in {"trujący", "śmiertelny", "smiertelnie trujacy"} or "toksycz" in st:
            toxic_or_deadly_slugs.add(slug)
        if "śmiertel" in st or "smiertel" in st:
            lethal_slugs.append(slug)

    return edible_slugs, toxic_or_deadly_slugs, lethal_slugs


def load_dangerous_pairs(karty_path: str | Path = DEFAULT_KARTY_PATH) -> list[tuple[str, str]]:
    """Load unique (species_a, species_b) dangerous pairs from karty_sobowtory.json."""
    pairs_raw, _ = ev.load_pairs(Path(karty_path))
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for p in pairs_raw:
        a, b = str(p["pair"][0]), str(p["pair"][1])
        key = (a, b) if a <= b else (b, a)
        if key not in seen:
            seen.add(key)
            out.append((a, b))
    return out


def build_edible_to_toxic_twins(
    dangerous_pairs: Sequence[tuple[str, str]],
    edible_slugs: set[str],
    high_stakes_or_toxic_slugs: set[str],
) -> dict[str, set[str]]:
    """Map each edible species slug to its direct toxic/high-stakes look-alike twins."""
    twins: dict[str, set[str]] = defaultdict(set)
    for a, b in dangerous_pairs:
        if a in edible_slugs and b in high_stakes_or_toxic_slugs:
            twins[a].add(b)
        if b in edible_slugs and a in high_stakes_or_toxic_slugs:
            twins[b].add(a)
    return dict(twins)


def fuse_observation_frames(
    logits: np.ndarray | torch.Tensor | Sequence[Any],
    idx_to_class: dict[int, str],
    class_to_idx: dict[str, int],
    edible_slugs: set[str],
    high_stakes_slugs: set[str] | Sequence[str],
    temperature_frame: float = 0.80,
    temperature_multi: float | None = None,
    energy_threshold_frame: float = -6.73,
    energy_threshold_fused: float | None = None,
    min_top1_prob: float = 0.50,
    disagreement_prob_threshold: float = 0.70,
    high_stakes_veto_threshold: float = 0.20,
    veto_check_all_frames: bool = True,
    dangerous_pairs: Sequence[tuple[str, str]] | None = None,
    twin_pair_veto_threshold: float = 0.10,
    twin_pair_min_ratio: float = 5.0,
) -> MultiPhotoResult:
    """Execute 4-step multi-photo fusion pipeline on a batch of logits for one specimen."""
    if isinstance(logits, torch.Tensor):
        arr = logits.detach().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(logits, dtype=np.float64)

    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"Logits must be 1D or 2D array, got shape {arr.shape}")

    total_frames = arr.shape[0]
    if total_frames == 0:
        raise ValueError("Cannot fuse empty logits: observation must contain at least 1 frame.")

    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("Logits contain NaN or Inf values.")

    if temperature_multi is None:
        temperature_multi = temperature_frame

    if temperature_frame <= 0 or temperature_multi <= 0:
        raise ValueError("Temperatures must be strictly positive.")
    if twin_pair_veto_threshold < 0 or twin_pair_min_ratio < 0:
        raise ValueError("Twin pair veto thresholds must be non-negative.")

    high_stakes_set = set(high_stakes_slugs)
    high_stakes_indices = {class_to_idx[s]: s for s in high_stakes_set if s in class_to_idx}
    edible_to_twins = (
        build_edible_to_toxic_twins(dangerous_pairs, edible_slugs, high_stakes_set)
        if dangerous_pairs
        else {}
    )

    if energy_threshold_fused is None:
        energy_threshold_fused = energy_threshold_frame

    frame_energies = tm.energy(arr, temperature_frame)
    frame_probs = _softmax_2d(arr, temperature_frame)

    frame_predictions: list[FramePrediction] = []
    accepted_frames: list[int] = []
    rejected_frames: list[int] = []

    for i in range(total_frames):
        e_i = float(frame_energies[i])
        is_ood = bool(e_i > energy_threshold_frame)
        top1_idx = int(np.argmax(frame_probs[i]))
        top1_prob = float(frame_probs[i, top1_idx])
        top1_slug = idx_to_class.get(top1_idx, f"unknown_{top1_idx}")

        hs_probs = {
            s: float(frame_probs[i, c_idx])
            for c_idx, s in high_stakes_indices.items()
            if frame_probs[i, c_idx] >= 0.05
        }

        frame_predictions.append(
            FramePrediction(
                frame_idx=i,
                energy=e_i,
                is_ood=is_ood,
                top1_idx=top1_idx,
                top1_slug=top1_slug,
                top1_prob=top1_prob,
                high_stakes_probs=hs_probs,
            )
        )

        if is_ood:
            rejected_frames.append(i)
        else:
            accepted_frames.append(i)

    # Step 1: Per-frame OOD filter
    if len(accepted_frames) == 0:
        return MultiPhotoResult(
            status="ALL_FRAMES_OOD",
            predicted_slug=None,
            predicted_idx=None,
            confidence=0.0,
            energy=float(np.mean(frame_energies)),
            is_edible=False,
            confident_edible=False,
            accepted_frame_indices=[],
            rejected_frame_indices=rejected_frames,
            total_frames=total_frames,
            frame_predictions=frame_predictions,
        )

    # Step 2: Disagreement check
    confident_calls = [
        (i, frame_predictions[i].top1_idx, frame_predictions[i].top1_slug, frame_predictions[i].top1_prob)
        for i in accepted_frames
        if frame_predictions[i].top1_prob >= disagreement_prob_threshold
    ]
    if len(confident_calls) >= 2:
        distinct_classes = sorted({c[2] for c in confident_calls})
        if len(distinct_classes) > 1:
            return MultiPhotoResult(
                status="CONFLICT_DETECTED",
                predicted_slug=None,
                predicted_idx=None,
                confidence=0.0,
                energy=float(np.mean([frame_energies[i] for i in accepted_frames])),
                is_edible=False,
                confident_edible=False,
                accepted_frame_indices=accepted_frames,
                rejected_frame_indices=rejected_frames,
                total_frames=total_frames,
                frame_predictions=frame_predictions,
                conflict_species=distinct_classes,
            )

    # Step 3: Logit averaging + calibration
    accepted_logits = arr[accepted_frames]
    bar_z = np.mean(accepted_logits, axis=0, keepdims=True)
    fused_energy = float(tm.energy(bar_z, temperature_frame)[0])
    eff_temp = temperature_multi if len(accepted_frames) > 1 else temperature_frame
    fused_probs = _softmax_2d(bar_z, eff_temp)[0]

    fused_top1_idx = int(np.argmax(fused_probs))
    fused_confidence = float(fused_probs[fused_top1_idx])
    fused_slug = idx_to_class.get(fused_top1_idx, f"unknown_{fused_top1_idx}")
    is_edible = fused_slug in edible_slugs

    if fused_energy > energy_threshold_fused:
        return MultiPhotoResult(
            status="OOD",
            predicted_slug=fused_slug,
            predicted_idx=fused_top1_idx,
            confidence=fused_confidence,
            energy=fused_energy,
            is_edible=is_edible,
            confident_edible=False,
            accepted_frame_indices=accepted_frames,
            rejected_frame_indices=rejected_frames,
            total_frames=total_frames,
            frame_predictions=frame_predictions,
            fused_probabilities=fused_probs.tolist(),
            fused_logits=bar_z[0].tolist(),
        )

    if fused_confidence < min_top1_prob:
        return MultiPhotoResult(
            status="UNCLEAR",
            predicted_slug=fused_slug,
            predicted_idx=fused_top1_idx,
            confidence=fused_confidence,
            energy=fused_energy,
            is_edible=is_edible,
            confident_edible=False,
            accepted_frame_indices=accepted_frames,
            rejected_frame_indices=rejected_frames,
            total_frames=total_frames,
            frame_predictions=frame_predictions,
            fused_probabilities=fused_probs.tolist(),
            fused_logits=bar_z[0].tolist(),
        )

    # Step 4: High-Stakes Safety Veto
    veto_risks: list[dict[str, Any]] = []
    frames_to_check = range(total_frames) if veto_check_all_frames else accepted_frames

    if is_edible:
        for f_idx in frames_to_check:
            for hs_idx, hs_slug in high_stakes_indices.items():
                p_toxic = float(frame_probs[f_idx, hs_idx])
                if p_toxic >= high_stakes_veto_threshold:
                    veto_risks.append({
                        "slug": hs_slug,
                        "class_idx": hs_idx,
                        "probability": p_toxic,
                        "frame_idx": f_idx,
                        "reason": "high_stakes_threshold",
                    })

        direct_twins = sorted(edible_to_twins.get(fused_slug, set()))
        for twin_slug in direct_twins:
            if twin_slug not in class_to_idx:
                continue
            twin_idx = class_to_idx[twin_slug]

            for f_idx in frames_to_check:
                p_twin_f = float(frame_probs[f_idx, twin_idx])
                if p_twin_f >= twin_pair_veto_threshold:
                    veto_risks.append({
                        "slug": twin_slug,
                        "class_idx": twin_idx,
                        "probability": p_twin_f,
                        "frame_idx": f_idx,
                        "reason": "twin_pair_threshold",
                    })

            p_twin_fused = float(fused_probs[twin_idx])
            if p_twin_fused >= twin_pair_veto_threshold:
                veto_risks.append({
                    "slug": twin_slug,
                    "class_idx": twin_idx,
                    "probability": p_twin_fused,
                    "frame_idx": None,
                    "reason": "twin_pair_threshold_fused",
                })

            for f_idx in accepted_frames:
                p_edible_f = float(frame_probs[f_idx, fused_top1_idx])
                p_twin_f = float(frame_probs[f_idx, twin_idx])
                if p_edible_f < twin_pair_min_ratio * p_twin_f:
                    veto_risks.append({
                        "slug": twin_slug,
                        "class_idx": twin_idx,
                        "probability": p_twin_f,
                        "edible_probability": p_edible_f,
                        "ratio": float(p_edible_f / p_twin_f) if p_twin_f > 0 else float("inf"),
                        "frame_idx": f_idx,
                        "reason": "twin_pair_ratio_frame",
                    })

            if fused_confidence < twin_pair_min_ratio * p_twin_fused:
                veto_risks.append({
                    "slug": twin_slug,
                    "class_idx": twin_idx,
                    "probability": p_twin_fused,
                    "edible_probability": fused_confidence,
                    "ratio": float(fused_confidence / p_twin_fused) if p_twin_fused > 0 else float("inf"),
                    "frame_idx": None,
                    "reason": "twin_pair_ratio_fused",
                })

    if veto_risks:
        return MultiPhotoResult(
            status="HIGH_STAKES_VETO",
            predicted_slug=fused_slug,
            predicted_idx=fused_top1_idx,
            confidence=fused_confidence,
            energy=fused_energy,
            is_edible=is_edible,
            confident_edible=False,
            accepted_frame_indices=accepted_frames,
            rejected_frame_indices=rejected_frames,
            total_frames=total_frames,
            frame_predictions=frame_predictions,
            veto_risk_species=veto_risks,
            fused_probabilities=fused_probs.tolist(),
            fused_logits=bar_z[0].tolist(),
        )

    return MultiPhotoResult(
        status="OK",
        predicted_slug=fused_slug,
        predicted_idx=fused_top1_idx,
        confidence=fused_confidence,
        energy=fused_energy,
        is_edible=is_edible,
        confident_edible=is_edible,
        accepted_frame_indices=accepted_frames,
        rejected_frame_indices=rejected_frames,
        total_frames=total_frames,
        frame_predictions=frame_predictions,
        fused_probabilities=fused_probs.tolist(),
        fused_logits=bar_z[0].tolist(),
    )


def fit_multi_photo_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    obs_ids: Sequence[str],
    *,
    temperature_frame: float,
    energy_threshold_frame: float,
) -> float:
    """Fit T_multi on mean logits of multi-photo observations (val split only)."""
    obs_map: dict[str, list[int]] = defaultdict(list)
    for i, oid in enumerate(obs_ids):
        obs_map[str(oid) if oid else f"frame_{i}"].append(i)

    frame_energies = tm.energy(logits, temperature_frame)
    mean_logits: list[np.ndarray] = []
    mean_labels: list[int] = []
    for idxs in obs_map.values():
        if len(idxs) <= 1:
            continue
        acc = [i for i in idxs if float(frame_energies[i]) <= energy_threshold_frame]
        if len(acc) <= 1:
            continue
        mean_logits.append(np.mean(logits[acc], axis=0))
        mean_labels.append(int(labels[idxs[0]]))

    if not mean_logits:
        return float(temperature_frame)
    return float(
        tm.fit_temperature(
            np.stack(mean_logits, axis=0),
            np.asarray(mean_labels, dtype=np.int64),
        )
    )


def evaluate_multi_photo_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    obs_ids: Sequence[str],
    class_names: Sequence[str],
    *,
    edible_slugs: set[str],
    toxic_slugs: set[str],
    high_stakes_slugs: set[str] | Sequence[str],
    dangerous_pairs: Sequence[tuple[str, str]] | None = None,
    temperature_frame: float = 0.80,
    temperature_multi: float | None = None,
    energy_threshold_frame: float = -6.73,
    min_top1_prob: float = 0.50,
    disagreement_threshold: float = 0.70,
    veto_threshold: float = 0.20,
    twin_pair_veto_threshold: float = 0.10,
    twin_pair_min_ratio: float = 5.0,
) -> dict[str, Any]:
    """Evaluate 4-step multi-photo fusion on a split's precomputed logits (e.g. val)."""
    idx_to_class = {i: name for i, name in enumerate(class_names)}
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    hs_set = set(high_stakes_slugs)

    if temperature_multi is None:
        temperature_multi = fit_multi_photo_temperature(
            logits,
            labels,
            obs_ids,
            temperature_frame=temperature_frame,
            energy_threshold_frame=energy_threshold_frame,
        )

    obs_map: dict[str, list[int]] = defaultdict(list)
    for i, oid in enumerate(obs_ids):
        key = str(oid) if oid else f"frame_{i}"
        obs_map[key].append(i)

    multi_obs = {oid: idxs for oid, idxs in obs_map.items() if len(idxs) > 1}
    single_obs = {oid: idxs for oid, idxs in obs_map.items() if len(idxs) == 1}

    def _run_group(group: dict[str, list[int]]) -> dict[str, Any]:
        status_counts: dict[str, int] = defaultdict(int)
        accepted = 0
        correct = 0
        toxic_as_edible = 0
        raw_correct = 0
        n_frames = 0

        for idxs in group.values():
            n_frames += len(idxs)
            gt_idx = int(labels[idxs[0]])
            gt_slug = idx_to_class[gt_idx]
            is_true_toxic = gt_slug in toxic_slugs

            mean_z = np.mean(logits[idxs], axis=0)
            if int(np.argmax(mean_z)) == gt_idx:
                raw_correct += 1

            res = fuse_observation_frames(
                logits=logits[idxs],
                idx_to_class=idx_to_class,
                class_to_idx=class_to_idx,
                edible_slugs=edible_slugs,
                high_stakes_slugs=hs_set,
                temperature_frame=temperature_frame,
                temperature_multi=temperature_multi,
                energy_threshold_frame=energy_threshold_frame,
                energy_threshold_fused=energy_threshold_frame,
                min_top1_prob=min_top1_prob,
                disagreement_prob_threshold=disagreement_threshold,
                high_stakes_veto_threshold=veto_threshold,
                veto_check_all_frames=True,
                dangerous_pairs=dangerous_pairs,
                twin_pair_veto_threshold=twin_pair_veto_threshold,
                twin_pair_min_ratio=twin_pair_min_ratio,
            )
            status_counts[res.status] += 1
            if res.status == "OK":
                accepted += 1
                if res.predicted_slug == gt_slug:
                    correct += 1
                if is_true_toxic and res.predicted_slug in edible_slugs:
                    toxic_as_edible += 1

        n_obs = len(group)
        return {
            "n_observations": n_obs,
            "n_frames": n_frames,
            "raw_mean_logit_accuracy": float(raw_correct / n_obs) if n_obs else 0.0,
            "accepted_count": accepted,
            "keep_rate": float(accepted / n_obs) if n_obs else 0.0,
            "correct_count": correct,
            "conditional_accuracy": float(correct / accepted) if accepted else 0.0,
            "effective_accuracy": float(correct / n_obs) if n_obs else 0.0,
            "toxic_as_edible_count": toxic_as_edible,
            "status_counts": dict(sorted(status_counts.items())),
        }

    multi_summary = _run_group(multi_obs)
    single_summary = _run_group(single_obs)
    all_summary = {
        "n_observations": len(obs_map),
        "n_frames": len(labels),
        "accepted_count": multi_summary["accepted_count"] + single_summary["accepted_count"],
        "correct_count": multi_summary["correct_count"] + single_summary["correct_count"],
        "toxic_as_edible_count": multi_summary["toxic_as_edible_count"] + single_summary["toxic_as_edible_count"],
    }
    all_summary["keep_rate"] = (
        float(all_summary["accepted_count"] / all_summary["n_observations"])
        if all_summary["n_observations"]
        else 0.0
    )
    all_summary["conditional_accuracy"] = (
        float(all_summary["correct_count"] / all_summary["accepted_count"])
        if all_summary["accepted_count"]
        else 0.0
    )
    all_summary["effective_accuracy"] = (
        float(all_summary["correct_count"] / all_summary["n_observations"])
        if all_summary["n_observations"]
        else 0.0
    )

    return {
        "parameters": {
            "temperature_frame": float(temperature_frame),
            "temperature_multi": float(temperature_multi),
            "energy_threshold_frame": float(energy_threshold_frame),
            "min_top1_prob": float(min_top1_prob),
            "disagreement_threshold": float(disagreement_threshold),
            "veto_threshold": float(veto_threshold),
            "twin_pair_veto_threshold": float(twin_pair_veto_threshold),
            "twin_pair_min_ratio": float(twin_pair_min_ratio),
        },
        "multi_photo": multi_summary,
        "single_photo": single_summary,
        "all_observations": all_summary,
        "passed": bool(
            multi_summary["toxic_as_edible_count"] == 0
            and all_summary["toxic_as_edible_count"] == 0
            and multi_summary["conditional_accuracy"] >= 0.85
        ),
    }


def _load_run_defaults(run_dir: Path) -> tuple[list[str], float, float]:
    metrics = json.loads((run_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))
    labels = list(metrics["labels"])
    temp = float(metrics.get("temperature", 1.0))
    ood_report_path = run_dir / "eval" / "ood" / "ood_report.json"
    if ood_report_path.exists():
        ood_rep = json.loads(ood_report_path.read_text(encoding="utf-8"))
        theta = float(ood_rep["gates"]["0.95"]["energy_threshold"])
    else:
        theta = float("inf")
    return labels, temp, theta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate 4-step multi-photo fusion on val logits.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run directory (reads eval/logits_val.npz)")
    parser.add_argument("--logits-npz", type=Path, default=None, help="Optional override path to logits_val.npz")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write multi_photo_val.json")
    parser.add_argument("--karty-path", type=Path, default=DEFAULT_KARTY_PATH)
    parser.add_argument("--coverage-csv", type=Path, default=DEFAULT_COVERAGE_PATH)
    parser.add_argument("--temperature-frame", type=float, default=None)
    parser.add_argument("--temperature-multi", type=float, default=None)
    parser.add_argument("--energy-threshold", type=float, default=None)
    parser.add_argument("--min-top1-prob", type=float, default=0.50)
    parser.add_argument("--disagreement-threshold", type=float, default=0.70)
    parser.add_argument("--veto-threshold", type=float, default=0.20)
    parser.add_argument("--twin-pair-veto-threshold", type=float, default=0.10)
    parser.add_argument("--twin-pair-min-ratio", type=float, default=5.0)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    labels, default_temp, default_theta = _load_run_defaults(args.run_dir)
    npz_path = args.logits_npz or (args.run_dir / "eval" / "logits_val.npz")
    z = np.load(npz_path, allow_pickle=True)

    edible_slugs, toxic_slugs, lethal_slugs = load_species_edibility_sets(args.karty_path)
    hs_slugs = set(ev.load_high_stakes(args.coverage_csv))
    cfg_path = args.run_dir / "config.json"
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
    pairs = load_dangerous_pairs(args.karty_path)

    report = evaluate_multi_photo_logits(
        logits=z["logits"],
        labels=z["labels"],
        obs_ids=z["obs"].tolist(),
        class_names=labels,
        edible_slugs=edible_slugs,
        toxic_slugs=toxic_slugs,
        high_stakes_slugs=hs_slugs,
        dangerous_pairs=pairs,
        temperature_frame=args.temperature_frame if args.temperature_frame is not None else default_temp,
        temperature_multi=args.temperature_multi,
        energy_threshold_frame=args.energy_threshold if args.energy_threshold is not None else default_theta,
        min_top1_prob=args.min_top1_prob,
        disagreement_threshold=args.disagreement_threshold,
        veto_threshold=args.veto_threshold,
        twin_pair_veto_threshold=args.twin_pair_veto_threshold,
        twin_pair_min_ratio=args.twin_pair_min_ratio,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "multi_photo_val.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved multi-photo report to %s", out_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
