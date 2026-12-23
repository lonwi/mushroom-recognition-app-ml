"""Baseline classifier training on the ``pack_shards`` WebDataset shards (GM-4).

Usage::

    python -m grzybobranie_ml.train --run-id baseline-effv2s-01
    python -m grzybobranie_ml.train --run-id baseline-effv2s-01      # resumes from last.pt
    python -m grzybobranie_ml.train --run-id smoke --max-steps 300 --set train.epochs=1

Outputs (gitignored) go to ``runs/<run_id>/``: ``config.json`` (resolved),
``train_log.jsonl``, ``history.json``, ``status.json``, ``checkpoints/last.pt``
(resume state, written atomically every ``train.ckpt_every_steps`` optimiser
steps and after every epoch) and ``checkpoints/best.pt`` (weights selected on
val macro-F1, tie-break top-1). Test is never touched here; see ``evaluate``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from grzybobranie_ml import class_merge as cm
from grzybobranie_ml import train_data as td
from grzybobranie_ml.train_metrics import classification_metrics

DEFAULT_CONFIG = Path("configs/train_baseline.json")
CONFIG_SCHEMA = "train_baseline.v1"
_REQUIRED = {
    "data": [
        "shards_dir",
        "labels",
        "num_classes",
        "image_size",
        "num_workers",
        "shuffle_buffer",
    ],
    "model": ["name", "pretrained", "drop_rate", "drop_path_rate", "normalization"],
    "optim": [
        "lr",
        "head_lr_mult",
        "weight_decay",
        "warmup_epochs",
        "min_lr_ratio",
        "grad_clip",
    ],
    "train": [
        "epochs",
        "batch_size",
        "grad_accum",
        "amp",
        "label_smoothing",
        "freeze_backbone_epochs",
        "seed",
        "ckpt_every_steps",
        "log_every_steps",
    ],
    "imbalance": ["strategy", "power"],
    "augment": [
        "crop_scale",
        "crop_ratio",
        "hflip",
        "brightness",
        "contrast",
        "saturation",
        "blur_p",
    ],
    "ema": ["enabled", "decay"],
}


class ConfigError(ValueError):
    pass


# --------------------------------------------------------------------------- config


def _set_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise ConfigError(f"--set {dotted}: unknown section {k!r}")
        node = node[k]
    if keys[-1] not in node:
        raise ConfigError(f"--set {dotted}: unknown key {keys[-1]!r}")
    node[keys[-1]] = value


def apply_overrides(cfg: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        _set_path(cfg, key.strip(), value)
    return cfg


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    if cfg.get("schema") != CONFIG_SCHEMA:
        raise ConfigError(f"config schema must be {CONFIG_SCHEMA!r}")
    for section, keys in _REQUIRED.items():
        if not isinstance(cfg.get(section), dict):
            raise ConfigError(f"config section {section!r} is missing")
        missing = [k for k in keys if k not in cfg[section]]
        if missing:
            raise ConfigError(f"config {section}: missing {missing}")
    if cfg["imbalance"]["strategy"] not in ("loss_weights", "none"):
        raise ConfigError("imbalance.strategy must be 'loss_weights' or 'none'")
    if cfg["model"]["normalization"] not in ("p1_baseline", "backbone"):
        raise ConfigError("model.normalization must be 'p1_baseline' or 'backbone'")
    if cfg["train"]["amp"] not in ("bf16", "fp16", "off"):
        raise ConfigError("train.amp must be bf16, fp16 or off")
    for key in ("epochs", "batch_size", "grad_accum"):
        if int(cfg["train"][key]) < 1:
            raise ConfigError(f"train.{key} must be >= 1")
    if not 0 <= float(cfg["train"]["label_smoothing"]) <= 0.1:
        raise ConfigError("train.label_smoothing must be in [0, 0.1] (P3)")
    aug = cfg["augment"]  # optional keys: rotate_deg, rotate_p, jpeg_p, jpeg_quality
    for key in ("rotate_p", "jpeg_p"):
        if not 0 <= float(aug.get(key, 0.0)) <= 1:
            raise ConfigError(f"augment.{key} must be in [0, 1]")
    if not 0 <= float(aug.get("rotate_deg", 0.0)) <= 45:
        raise ConfigError("augment.rotate_deg must be in [0, 45]")
    jq = aug.get("jpeg_quality", (40, 95))
    if len(jq) != 2 or not 1 <= int(jq[0]) <= int(jq[1]) <= 100:
        raise ConfigError("augment.jpeg_quality must be [low, high] within 1..100")
    if cfg["train"]["freeze_backbone_epochs"] >= cfg["train"]["epochs"]:
        raise ConfigError("train.freeze_backbone_epochs must be < train.epochs")
    if "class_merge" in cfg["data"]:
        try:
            cm.validate_class_merge_spec(cfg["data"]["class_merge"])
        except cm.ClassMergeError as exc:
            raise ConfigError(str(exc)) from exc
    _validate_oe(cfg)
    return cfg


# Optional sections (absent = off; an absent section leaves config_hash, the loss and
# the RNG stream exactly as before):
#   "oe":          Energy-Bounded Outlier Exposure on an external CC0 image set
#   "safety_loss": asymmetric extra penalty on toxic -> edible probability mass
_OE_KEYS = {
    "enabled",
    "manifest",
    "images_dir",
    "lambda",
    "margin_in",
    "margin_out",
    "temperature",
    "batch_size",
    "num_workers",
    "check_disjoint",
    "allow_hf_reserve_licenses",
    "fungal_fraction",
    "balance_fungal_species",
    "root_map",
    "samples_per_epoch",
}
_SAFETY_KEYS = {"enabled", "lambda", "general_weight", "pairs_json"}


def _validate_oe(cfg: dict[str, Any]) -> None:
    oe_cfg = cfg.get("oe")
    if oe_cfg is not None:
        if not isinstance(oe_cfg, dict):
            raise ConfigError("oe must be an object")
        unknown = set(oe_cfg) - _OE_KEYS
        if unknown:
            raise ConfigError(f"oe: unknown keys {sorted(unknown)}")
        if oe_cfg.get("enabled"):
            for key in ("manifest", "lambda", "margin_in", "margin_out"):
                if key not in oe_cfg:
                    raise ConfigError(f"oe.{key} is required when oe.enabled")
            if float(oe_cfg["lambda"]) < 0:
                raise ConfigError("oe.lambda must be >= 0")
            if float(oe_cfg["margin_in"]) >= float(oe_cfg["margin_out"]):
                raise ConfigError("oe.margin_in must be < oe.margin_out")
            if float(oe_cfg.get("temperature", 1.0)) <= 0:
                raise ConfigError("oe.temperature must be > 0")
            if int(oe_cfg.get("batch_size", 16)) < 1:
                raise ConfigError("oe.batch_size must be >= 1")
            if "fungal_fraction" in oe_cfg:
                ff = float(oe_cfg["fungal_fraction"])
                if not 0.0 <= ff <= 1.0:
                    raise ConfigError("oe.fungal_fraction must be in [0, 1]")
    sl = cfg.get("safety_loss")
    if sl is not None:
        if not isinstance(sl, dict):
            raise ConfigError("safety_loss must be an object")
        unknown = set(sl) - _SAFETY_KEYS
        if unknown:
            raise ConfigError(f"safety_loss: unknown keys {sorted(unknown)}")
        if float(sl.get("lambda", 0.0)) < 0 or float(sl.get("general_weight", 0.0)) < 0:
            raise ConfigError("safety_loss.lambda and general_weight must be >= 0")


def load_config(path: Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_config(apply_overrides(cfg, overrides))


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- model


class TinyTestCNN(nn.Module):
    """A few-kB CNN used only by the unit tests (``model.name = "tiny_test_cnn"``)."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(16, num_classes)

    def get_classifier(self) -> nn.Module:
        return self.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(
    mcfg: dict[str, Any], num_classes: int
) -> tuple[nn.Module, dict[str, Any]]:
    """Return the model and its data config (mean/std on the 0..1 scale)."""
    p1 = {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}
    if mcfg["name"] == "tiny_test_cnn":
        return TinyTestCNN(num_classes), p1
    import timm

    model = timm.create_model(
        mcfg["name"],
        pretrained=bool(mcfg["pretrained"]),
        num_classes=num_classes,
        drop_rate=float(mcfg["drop_rate"]),
        drop_path_rate=float(mcfg["drop_path_rate"]),
    )
    if mcfg.get("grad_checkpointing"):
        model.set_grad_checkpointing(True)
    if mcfg["normalization"] == "backbone":
        dc = timm.data.resolve_model_data_config(model)
        return model, {"mean": list(dc["mean"]), "std": list(dc["std"])}
    return model, p1


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    groups: dict[tuple[str, bool], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        part = "head" if id(p) in head_ids else "backbone"
        decay = p.ndim > 1 and not name.endswith(".bias")
        groups.setdefault((part, decay), []).append(p)
    return [
        {"params": ps, "part": part, "weight_decay": weight_decay if decay else 0.0}
        for (part, decay), ps in sorted(groups.items())
    ]


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad_(trainable)


# --------------------------------------------------------------------------- schedule


class Schedule:
    """Per-group LR factor: linear warmup + cosine to ``min_lr_ratio``.

    The head warms up from step 0. The backbone is frozen for
    ``freeze_steps`` and then gets its own linear warmup of ``warmup_steps``
    on top of the shared cosine curve.
    """

    def __init__(self, total: int, warmup: int, freeze: int, min_ratio: float) -> None:
        self.total, self.warmup, self.freeze, self.min_ratio = (
            max(1, total),
            warmup,
            freeze,
            min_ratio,
        )

    def _cos(self, step: int) -> float:
        prog = min(1.0, step / self.total)
        return self.min_ratio + (1 - self.min_ratio) * 0.5 * (
            1 + math.cos(math.pi * prog)
        )

    def factor(self, part: str, step: int) -> float:
        if part == "backbone":
            if step < self.freeze:
                return 0.0
            warm = min(1.0, (step - self.freeze + 1) / max(1, self.warmup))
        else:
            warm = min(1.0, (step + 1) / max(1, self.warmup))
        return self._cos(step) * warm


# --------------------------------------------------------------------------- helpers


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _amp_dtype(amp: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or amp == "off":
        return None
    if amp == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def make_loader(
    ds: td.ShardStream, batch_size: int, workers: int, *, drop_last: bool
) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        persistent_workers=False,
        prefetch_factor=4 if workers > 0 else None,
    )


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    model.eval()
    logits, labels, keys, obs = [], [], [], []
    for x, y, k, o in loader:
        x = x.to(device, non_blocking=True)
        if device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(
            device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            z = model(x)
        logits.append(z.float().cpu().numpy())
        labels.append(y.numpy())
        keys += list(k)
        obs += list(o)
    if not logits:
        return {
            "logits": np.zeros((0, 0), np.float32),
            "labels": np.zeros(0, np.int64),
            "keys": [],
            "obs": [],
        }
    return {
        "logits": np.concatenate(logits).astype(np.float32),
        "labels": np.concatenate(labels).astype(np.int64),
        "keys": keys,
        "obs": obs,
    }


def _summary(m: dict[str, Any]) -> dict[str, Any]:
    return {
        k: m[k] for k in ("n", "top1", "top5", "macro_f1", "macro_recall") if k in m
    }


def _better(a: dict[str, Any], b: dict[str, Any] | None) -> bool:
    if b is None:
        return True
    return (a["macro_f1"], a["top1"]) > (b["macro_f1"], b["top1"])


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- training


class Trackio:
    """Optional local Trackio logging (``logging.trackio``); never fatal."""

    def __init__(
        self, enabled: bool, run_dir: Path, run_id: str, cfg: dict[str, Any]
    ) -> None:
        self.mod = None
        if not enabled:
            return
        try:
            os.environ.setdefault("TRACKIO_DIR", str(run_dir.parent / "_trackio"))
            import trackio

            trackio.init(
                project="grzybobranie-ml", name=run_id, config=cfg, resume="allow"
            )
            self.mod = trackio
        except Exception as exc:  # noqa: BLE001
            print(f"[train] trackio disabled: {exc!r}", flush=True)

    def log(self, data: dict[str, Any]) -> None:
        if self.mod is not None:
            try:
                self.mod.log(data)
            except Exception as exc:  # noqa: BLE001
                print(f"[train] trackio log failed: {exc!r}", flush=True)

    def finish(self) -> None:
        if self.mod is not None:
            try:
                self.mod.finish()
            except Exception as exc:  # noqa: BLE001
                print(f"[train] trackio finish failed: {exc!r}", flush=True)


def train(
    cfg: dict[str, Any],
    run_dir: Path,
    *,
    max_steps: int | None = None,
    device: torch.device | None = None,
    hf_revision: str | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "config.json").is_file():
        _atomic_json(run_dir / "config.json", cfg)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dcfg, mcfg, ocfg, tcfg = cfg["data"], cfg["model"], cfg["optim"], cfg["train"]

    merge_spec = dcfg.get("class_merge")
    shards = td.load_shard_index(
        Path(dcfg["shards_dir"]),
        Path(dcfg["labels"]),
        expected_num_classes=None if merge_spec else int(dcfg["num_classes"]),
        hf_revision=hf_revision,
    )
    merge_plan = cm.build_class_merge(shards.labels, merge_spec)
    active_labels = list(merge_plan.merged_labels) if merge_plan else list(shards.labels)
    k = len(active_labels)
    if k != int(dcfg["num_classes"]):
        raise ConfigError(
            f"data.num_classes={dcfg['num_classes']} does not match effective K={k}"
        )
    label_map = merge_plan.index_map if merge_plan else None
    train_class_counts = (
        merge_plan.remap_counts(shards.class_counts["train"])
        if merge_plan
        else shards.class_counts["train"]
    )
    n_train = shards.samples["train"]
    if n_train == 0 or not shards.shards["val"]:
        raise td.ShardIndexError("need train and val shards")

    _seed_all(int(tcfg["seed"]))
    model, norm = build_model(mcfg, k)
    model.to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ema = None
    if cfg["ema"]["enabled"]:
        from timm.utils import ModelEmaV3

        ema = ModelEmaV3(model, decay=float(cfg["ema"]["decay"]), use_warmup=True)

    groups = param_groups(model, float(ocfg["weight_decay"]))
    for g in groups:
        g["base_lr"] = float(ocfg["lr"]) * (
            float(ocfg["head_lr_mult"]) if g["part"] == "head" else 1.0
        )
        g["lr"] = 0.0
    opt = torch.optim.AdamW(
        groups, lr=float(ocfg["lr"]), betas=(0.9, 0.999), fused=device.type == "cuda"
    )
    amp_dtype = _amp_dtype(tcfg["amp"], device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    bs, accum, epochs = (
        int(tcfg["batch_size"]),
        int(tcfg["grad_accum"]),
        int(tcfg["epochs"]),
    )
    micro_per_epoch = max(1, n_train // bs)
    steps_per_epoch = max(1, micro_per_epoch // accum)
    sched = Schedule(
        total=epochs * steps_per_epoch,
        warmup=round(float(ocfg["warmup_epochs"]) * steps_per_epoch),
        freeze=int(tcfg["freeze_backbone_epochs"]) * steps_per_epoch,
        min_ratio=float(ocfg["min_lr_ratio"]),
    )

    weights = None
    if cfg["imbalance"]["strategy"] == "loss_weights":
        weights = td.class_weights(
            train_class_counts, float(cfg["imbalance"]["power"])
        )
    criterion: nn.Module = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, device=device) if weights else None,
        label_smoothing=float(tcfg["label_smoothing"]),
    )
    sl_cfg = cfg.get("safety_loss") or {}
    if sl_cfg.get("enabled"):
        from grzybobranie_ml import oe as oe_mod

        toxic, edible, pairs = oe_mod.toxic_edible_from_pairs_json(
            Path(sl_cfg.get("pairs_json", "configs/karty_sobowtory.json"))
        )
        if merge_plan is not None:
            toxic, edible, pairs = merge_plan.remap_toxic_edible_pairs(
                toxic, edible, pairs
            )
        criterion = oe_mod.SafetyCrossEntropyLoss(
            oe_mod.danger_mask(
                active_labels,
                toxic,
                edible,
                pairs,
                float(sl_cfg.get("general_weight", 0.25)),
            ),
            class_weights=torch.tensor(weights) if weights else None,
            label_smoothing=float(tcfg["label_smoothing"]),
            safety_lambda=float(sl_cfg.get("lambda", 0.5)),
        ).to(device)

    acfg = cfg["augment"]
    size = int(dcfg["image_size"])
    train_tf = td.TrainAugment(
        size=size,
        mean=norm["mean"],
        std=norm["std"],
        crop_scale=acfg["crop_scale"],
        crop_ratio=acfg["crop_ratio"],
        hflip=float(acfg["hflip"]),
        brightness=float(acfg["brightness"]),
        contrast=float(acfg["contrast"]),
        saturation=float(acfg["saturation"]),
        blur_p=float(acfg["blur_p"]),
        rotate_deg=float(acfg.get("rotate_deg", 0.0)),
        rotate_p=float(acfg.get("rotate_p", 0.0)),
        jpeg_p=float(acfg.get("jpeg_p", 0.0)),
        jpeg_quality=tuple(int(q) for q in acfg.get("jpeg_quality", (40, 95))),
    )
    eval_tf = td.EvalTransform(
        size=size, mean=norm["mean"], std=norm["std"], float32=True
    )
    workers = int(dcfg["num_workers"])
    train_ds = td.ShardStream(
        shards.shards["train"],
        train_tf,
        shuffle=True,
        shuffle_buffer=int(dcfg["shuffle_buffer"]),
        seed=int(tcfg["seed"]),
        label_map=label_map,
    )
    val_ds = td.ShardStream(
        shards.shards["val"], eval_tf, shuffle=False, label_map=label_map
    )

    oe_cfg = cfg.get("oe") or {}
    oe_ds = oe_loss = None
    oe_sample_weights: list[float] | None = None
    oe_lambda = 0.0
    if oe_cfg.get("enabled") and float(oe_cfg["lambda"]) > 0:
        from grzybobranie_ml import oe as oe_mod

        oe_manifest = Path(oe_cfg["manifest"])
        oe_images = Path(oe_cfg.get("images_dir") or oe_manifest.parent)
        oe_root_map = oe_cfg.get("root_map")
        oe_allow_reserve = bool(oe_cfg.get("allow_hf_reserve_licenses", False))
        oe_rows = oe_mod.load_oe_manifest(oe_manifest)
        if oe_cfg.get("check_disjoint", True):
            rep_ = oe_mod.check_oe_manifest(
                oe_manifest,
                oe_images,
                oe_mod._reference_rows(
                    Path(
                        dcfg.get("split_manifest", "data/splits/split_manifest.parquet")
                    ),
                    None,
                ),
                verify_files=False,
                allow_hf_reserve_licenses=oe_allow_reserve,
                root_map=oe_root_map,
            )
            if not rep_["ok"]:
                raise ConfigError(f"OE manifest rejected: {rep_['problems']}")
        oe_ds = oe_mod.OEImageDataset(
            oe_rows,
            oe_images,
            train_tf,
            seed=int(tcfg["seed"]),
            root_map=oe_root_map,
        )
        if "fungal_fraction" in oe_cfg or oe_cfg.get("balance_fungal_species", False):
            oe_sample_weights = oe_mod.compute_oe_sample_weights(
                oe_rows,
                fungal_fraction=float(oe_cfg.get("fungal_fraction", 0.75)),
                balance_fungal_species=bool(
                    oe_cfg.get("balance_fungal_species", True)
                ),
            )
        oe_loss = oe_mod.EnergyBoundedOELoss(
            margin_in=float(oe_cfg["margin_in"]),
            margin_out=float(oe_cfg["margin_out"]),
            temperature=float(oe_cfg.get("temperature", 1.0)),
        )
        oe_lambda = float(oe_cfg["lambda"])

    def oe_batches(epoch: int):
        """Endless OE batches; own torch.Generator, so the global RNG is untouched."""
        assert oe_ds is not None
        oe_ds.set_epoch(epoch)
        cycle = 0
        oe_bs = int(oe_cfg.get("batch_size", 16))
        n_w = int(oe_cfg.get("num_workers", 2))
        while True:
            gen = torch.Generator().manual_seed(
                int(tcfg["seed"]) * 1000 + epoch * 37 + cycle
            )
            if oe_sample_weights is not None:
                n_draw = int(oe_cfg.get("samples_per_epoch", len(oe_ds)))
                sampler = WeightedRandomSampler(
                    weights=oe_sample_weights,
                    num_samples=max(oe_bs, n_draw),
                    replacement=True,
                    generator=gen,
                )
                dl = DataLoader(
                    oe_ds,
                    batch_size=oe_bs,
                    sampler=sampler,
                    num_workers=n_w,
                    drop_last=len(oe_ds) >= oe_bs,
                    pin_memory=torch.cuda.is_available(),
                )
            else:
                dl = DataLoader(
                    oe_ds,
                    batch_size=oe_bs,
                    shuffle=True,
                    generator=gen,
                    num_workers=n_w,
                    drop_last=len(oe_ds) >= oe_bs,
                    pin_memory=torch.cuda.is_available(),
                )
            yield from dl
            cycle += 1

    state: dict[str, Any] = {
        "epoch": 0,
        "micro_in_epoch": 0,
        "global_step": 0,
        "resume_round": 0,
        "best": None,
        "history": [],
    }
    last = ckpt_dir / "last.pt"
    if last.is_file():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["config_hash"] != config_hash(cfg):
            raise ConfigError(
                f"{last} was written with a different config; use a new --run-id"
            )
        model.load_state_dict(ck["model"])
        if ema is not None and ck.get("ema") is not None:
            ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        state.update({k_: ck[k_] for k_ in state})
        state["resume_round"] += 1
        random.setstate(ck["rng"]["python"])
        np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"])
        print(
            f"[train] resumed {last}: epoch {state['epoch']} micro {state['micro_in_epoch']} "
            f"step {state['global_step']}",
            flush=True,
        )

    meta = {
        "labels": active_labels,
        "num_classes": k,
        "normalization": norm,
        "preprocessing": eval_tf.preprocessing(),
        "class_weights": weights,
        "train_class_counts": shards.class_counts["train"],
        "shards_index": {
            key: shards.index.get(key)
            for key in (
                "hf_revision",
                "split_manifest_sha256",
                "labels_sha256",
                "seed",
                "split_salt_fingerprint",
            )
        },
        "steps_per_epoch": steps_per_epoch,
        "total_steps": sched.total,
    }
    _atomic_json(run_dir / "meta.json", meta)
    tracker = Trackio(
        bool(cfg.get("logging", {}).get("trackio", False)), run_dir, run_dir.name, cfg
    )
    log_fh = open(run_dir / "train_log.jsonl", "a", encoding="utf-8")  # noqa: SIM115

    def save_last() -> None:
        _atomic_save(
            {
                "model": model.state_dict(),
                "ema": ema.state_dict() if ema is not None else None,
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "config_hash": config_hash(cfg),
                "rng": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                },
                **{
                    k_: state[k_]
                    for k_ in (
                        "epoch",
                        "micro_in_epoch",
                        "global_step",
                        "resume_round",
                        "best",
                        "history",
                    )
                },
            },
            last,
        )

    def write_status(extra: dict[str, Any]) -> None:
        _atomic_json(
            run_dir / "status.json",
            {
                "updated": _now(),
                "epoch": state["epoch"],
                "epochs": epochs,
                "global_step": state["global_step"],
                "total_steps": sched.total,
                "best": state["best"],
                **extra,
            },
        )

    def set_lrs(step: int) -> None:
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * sched.factor(g["part"], step)

    stopped = False
    t_start = time.time()
    steps_at_start = state["global_step"]
    while state["epoch"] < epochs and not stopped:
        epoch = state["epoch"]
        frozen = epoch < int(tcfg["freeze_backbone_epochs"])
        set_backbone_trainable(model, not frozen)
        model.train()
        if frozen:  # keep backbone BN statistics fixed while only the head trains
            for mod in model.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.eval()
        round_ = state["resume_round"] if state["micro_in_epoch"] else 0
        train_ds.set_epoch(epoch, round_)
        loader = make_loader(train_ds, bs, workers, drop_last=True)
        it = iter(loader)
        oe_it = oe_batches(epoch) if oe_ds is not None and not frozen else None
        oe_sum = 0.0
        loss_sum, loss_n, seen, t_log = 0.0, 0, 0, time.time()
        set_lrs(state["global_step"])
        opt.zero_grad(set_to_none=True)
        while state["micro_in_epoch"] < micro_per_epoch:
            try:
                x, y, _, _ = next(it)
            except StopIteration:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            if oe_it is None:
                with torch.autocast(
                    device.type, dtype=amp_dtype, enabled=amp_dtype is not None
                ):
                    loss = criterion(model(x), y) / accum
            else:
                assert oe_loss is not None
                xo = next(oe_it).to(device, non_blocking=True)
                xx = torch.cat([x, xo])
                if device.type == "cuda":
                    xx = xx.contiguous(memory_format=torch.channels_last)
                with torch.autocast(
                    device.type, dtype=amp_dtype, enabled=amp_dtype is not None
                ):
                    z = model(xx)
                    zi, zo = z[: x.shape[0]], z[x.shape[0] :]
                    l_oe = oe_loss(zi, zo)
                    loss = (criterion(zi, y) + oe_lambda * l_oe) / accum
                oe_sum += float(l_oe.detach())
            scaler.scale(loss).backward()
            loss_sum += float(loss.detach()) * accum
            loss_n += 1
            seen += int(x.shape[0])
            state["micro_in_epoch"] += 1
            if state["micro_in_epoch"] % accum:
                continue
            scaler.unscale_(opt)
            if float(ocfg["grad_clip"]) > 0:
                nn.utils.clip_grad_norm_(model.parameters(), float(ocfg["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model, step=state["global_step"])
            state["global_step"] += 1
            set_lrs(state["global_step"])
            step = state["global_step"]
            if step % int(tcfg["log_every_steps"]) == 0:
                dt = max(1e-9, time.time() - t_log)
                ips = seen / dt
                rec = {
                    "time": _now(),
                    "epoch": epoch,
                    "step": step,
                    "loss": loss_sum / max(1, loss_n),
                    "lr_backbone": max(
                        (g["lr"] for g in opt.param_groups if g["part"] == "backbone"),
                        default=0.0,
                    ),
                    "lr_head": max(
                        g["lr"] for g in opt.param_groups if g["part"] == "head"
                    ),
                    "img_per_s": ips,
                    "frozen_backbone": frozen,
                }
                if oe_it is not None:
                    rec["oe_loss"] = oe_sum / max(1, loss_n)
                if device.type == "cuda":
                    rec["vram_max_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
                    rec["vram_max_reserved_gb"] = (
                        torch.cuda.max_memory_reserved() / 2**30
                    )
                done = step - steps_at_start
                if done > 0:
                    per_step = (time.time() - t_start) / done
                    rec["eta_run_h"] = per_step * (sched.total - step) / 3600
                    rec["epoch_progress"] = state["micro_in_epoch"] / micro_per_epoch
                print("[train] " + json.dumps(rec), flush=True)
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
                tracker.log(
                    {k_: v for k_, v in rec.items() if isinstance(v, (int, float))}
                )
                write_status({"phase": "train", "last": rec})
                loss_sum, loss_n, seen, t_log = 0.0, 0, 0, time.time()
                oe_sum = 0.0
            if step % int(tcfg["ckpt_every_steps"]) == 0:
                save_last()
            if max_steps is not None and step >= max_steps:
                stopped = True
                break
        del it, loader, oe_it
        if stopped:
            save_last()
            write_status({"phase": "stopped_at_max_steps"})
            break

        # ---- end of epoch: validation (raw and EMA), best checkpoint
        val_loader = make_loader(val_ds, bs * 2, workers, drop_last=False)
        t_val = time.time()
        variants = {"raw": model}
        if ema is not None:
            variants["ema"] = ema.module
        results = {}
        for name, net in variants.items():
            pred = predict(net, val_loader, device, amp_dtype)
            results[name] = classification_metrics(pred["logits"], pred["labels"], k)
        rec = {
            "time": _now(),
            "epoch": epoch,
            "step": state["global_step"],
            "val_seconds": time.time() - t_val,
            **{f"val_{n}": _summary(m) for n, m in results.items()},
        }
        best_variant = max(
            results, key=lambda n: (results[n]["macro_f1"], results[n]["top1"])
        )
        cand = {
            "epoch": epoch,
            "variant": best_variant,
            **_summary(results[best_variant]),
        }
        if _better(cand, state["best"]):
            state["best"] = cand
            net = variants[best_variant]
            _atomic_save(
                {
                    "model": net.state_dict(),
                    "variant": best_variant,
                    "epoch": epoch,
                    "val": _summary(results[best_variant]),
                    "config": cfg,
                    "meta": meta,
                },
                ckpt_dir / "best.pt",
            )
            rec["new_best"] = True
        print("[train] " + json.dumps(rec), flush=True)
        log_fh.write(json.dumps(rec) + "\n")
        log_fh.flush()
        tracker.log(
            {
                f"val_{n}_{m}": results[n][m]
                for n in results
                for m in ("top1", "top5", "macro_f1")
            }
        )
        state["history"].append(rec)
        _atomic_json(run_dir / "history.json", state["history"])
        state["epoch"] = epoch + 1
        state["micro_in_epoch"] = 0
        save_last()
        write_status({"phase": "epoch_done", "last_val": rec})

    log_fh.close()
    tracker.finish()
    finished = state["epoch"] >= epochs
    if finished:
        write_status({"phase": "finished"})
    return {
        "finished": finished,
        "stopped": stopped,
        **{k_: state[k_] for k_ in ("epoch", "global_step", "best")},
    }


# --------------------------------------------------------------------------- CLI


def _hf_revision() -> str | None:
    p = Path("configs/data.json")
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8")).get("hf_dataset_revision")
    return None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m grzybobranie_ml.train", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument(
        "--run-id", required=True, help="runs/<run-id>; an existing run is resumed"
    )
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="key.path=json (new runs only)",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="stop after this optimiser step (smoke runs)",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-final-eval", action="store_true")
    args = ap.parse_args(argv)

    run_dir = args.runs_dir / args.run_id
    if str(run_dir.resolve()).startswith("/mnt/"):
        print("[train] refusing to write runs under /mnt (use ext4)", file=sys.stderr)
        return 2
    saved = run_dir / "config.json"
    if saved.is_file():
        cfg = validate_config(json.loads(saved.read_text(encoding="utf-8")))
        if args.overrides:
            print(
                "[train] resuming: --set ignored, the saved config.json is authoritative",
                file=sys.stderr,
            )
    else:
        cfg = load_config(args.config, args.overrides)
        run_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(saved, cfg)
    device = torch.device(args.device) if args.device else None
    print(
        f"[train] {_now()} run {run_dir} config {config_hash(cfg)} torch {torch.__version__}",
        flush=True,
    )
    res = train(
        cfg,
        run_dir,
        max_steps=args.max_steps,
        device=device,
        hf_revision=_hf_revision(),
    )
    print("[train] result " + json.dumps(res), flush=True)
    if (
        res["finished"]
        and not args.no_final_eval
        and cfg.get("eval", {}).get("final_eval", True)
    ):
        from grzybobranie_ml import evaluate

        return evaluate.main(["--run", str(run_dir), "--splits", "val"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
