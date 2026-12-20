# OE, OOD gate and calibration ported from the Antigravity branch (20.12.2026)

**Decision (Wojciech, 20.12.2026):** port Outlier Exposure (OE), the energy OOD evaluation and temperature calibration from the Antigravity worktree (`feat/p0-p6-ml-pipeline`, commit `efebc7c`) onto `main` as a separate PR. The worktree was only read; nothing in it was changed.

## What was ported, and how it was adapted

The Antigravity code works on CSV splits, its own dataset classes and MobileNetV4 checkpoints. It could not be copied as-is, so the useful parts were rewritten against `main`: K = 67, WebDataset shards, P1 preprocessing (`EvalTransform`) and the frozen `e14a78d9` split.

- `src/grzybobranie_ml/oe.py`
  - `EnergyBoundedOELoss`: Liu et al. 2020, with the smooth quadratic-then-linear hinge from Antigravity.
  - `SafetyCrossEntropyLoss`: CE plus `λ·mean(−log(1 − p_danger))`. The danger mask comes from `configs/karty_sobowtory.json`: dangerous pairs get weight 1.0, other toxic→edible cells get `general_weight`, and edible rows get 0.
  - `check_oe_manifest` and the CLI `python -m grzybobranie_ml.oe check` verify an OE manifest:
    - strictly CC0;
    - outside `data/ood-v1/`;
    - disjoint from the split manifest (train/val/test/ood) and the pinned HF manifest on photo_id, observation_id, sha256, original_sha256 and canonical URLs;
    - files present, with matching sha256.
  - `OEImageDataset`: per-sample RNG `seed:oe:epoch:idx`, so it never touches the global RNG.
- `src/grzybobranie_ml/train.py`: two optional config sections, `oe` and `safety_loss`.
  - **Both are off by default.** With a section absent or `enabled: false`, the loss, the data stream and the RNG are exactly as before. A test checks that the weights are bit-identical after 4 steps.
  - `configs/train_baseline.json` and `configs/train_effv2s_256.json` are unchanged. The config hash `282afeb8a554` of the 256 px runs is pinned in a test.
  - OE is used only after the backbone is unfrozen, as in Antigravity. ID and OE images go through one forward pass (so BatchNorm sees both); the OE batch comes from its own `torch.Generator`.
  - The OE manifest is checked for disjointness against `data.split_manifest` (default `data/splits/split_manifest.parquet`) before training.
- `configs/train_effv2s_256_oe.json`: a template equal to the 256 px config, plus:
  - `oe`: λ = 0.1, margins −7 / −3, OE batch 16;
  - `safety_loss` present but switched off.
- `src/grzybobranie_ml/calibrate_ood.py` (CLI `python -m grzybobranie_ml.calibrate_ood`)
  - Inputs: a `best.pt` checkpoint (EMA or raw, as selected in training), val from the shards, and the 4,451 ood-v1 rows of the split manifest. The ood rows are not in the shards, so they are read from a local copy of the HF images, with each file's sha256 checked.
  - It fits T on val and computes energy E = −T·logsumexp(z/T).
  - The thresholds keep 90 % and 95 % of val. AUROC and the FPR at those thresholds are measured on ood.
  - Outputs: `ood_report.json/.md` and `manifest_fragment.json`. The fragment holds the `calibration` and `ood` objects and validates against `schemas/model-manifest.schema.json`.
  - `calibration.calibrated` stays `false`, because the schema then requires `eceTest` and `nTest`, and this tool **never reads test**.

## Left out, for separate PRs

`export_tflite.py`, `quantization_drift.py`, `multi_photo.py`, `ship_gates.py` and `score_delegate_dump.py` (still untracked in the worktree). The network fetcher of `curate_oe.py` (iNaturalist and Wikimedia Commons downloads) is also not ported: the set `oe_cc0_v2` already exists, and only its verification is needed here.

## Verification on real data (20.12.2026, effv2s-256-01, best.pt = epoch 7 EMA, val + ood only)

| | value |
|---|---|
| n val / n ood | 13,104 / 4,451 (ood-v1@e14a78d9) |
| T | 0.7687 (val ECE 0.0997 → 0.0242, NLL 0.5163 → 0.4418) |
| AUROC (energy, T) | 0.8720 (T = 1: 0.8657) |
| threshold at 95 % val keep | E ≤ −5.2359 → FPR 0.5224 |
| threshold at 90 % val keep | E ≤ −5.8382 → FPR 0.3073 |

Most ood-v1 images are mushrooms outside the 67-class head (hard OOD), so energy alone lets through about half of them at 95 % val keep. The most common predictions for accepted OOD images are inocybe_geophylla, sparassis_crispa, hypholoma_fasciculare and galerina_marginata.

## OE data: `oe_cc0_v2`

- Location on the laptop: `~/.gemini/antigravity/worktrees/mushroom-recognition-app-ml/analyze_project_state/data/oe_cc0_v2/` (1,622 images, 137 MB, `oe_manifest.csv` sha256 `ce4a5a1c…a3d2`).
- Content: forest non-fungi, namely moss, ferns, conifers, deciduous trees, lichens, beetles, snails and understory plants.
- `oe check` against the frozen split manifest and the e14a78d9 HF manifest: **OK**. All 1,622 rows are CC0, there is no overlap, and all files are present with matching sha256.
- Not in git (images). Before the first OE run, copy it to `data/oe_cc0_v2/` in the repo (the path in the template config).

## Open points for Wojciech

1. ood-v1 is mostly hard fungal OOD, while oe_cc0_v2 has no fungi. OE on this set will probably help most with "not a mushroom" images and less with mushrooms outside the head. A fungal OE set would have to be disjoint from ood-v1.
2. OE margins (−7 / −3) were chosen from the energy distribution of effv2s-256-01. At T = 0.77, val energy p50 ≈ −7.05 and ood p95 ≈ −3.58. Treat them as a starting point.
3. VRAM: 64 ID + 16 OE images per step take more memory than the 256 px run (about 6.5 GB of 8 GB). If memory runs out, lower `oe.batch_size` to 8.
4. On resume, the OE stream restarts the current epoch's sequence. The classifier stream is not affected.
5. The OOD threshold is chosen on val only. ood-v1 is used only for measurement. If thresholds are later tuned on ood-v1, it should first be divided into a calibration part and a held-out part.
