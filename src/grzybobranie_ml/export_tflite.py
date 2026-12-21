"""Export trained PyTorch checkpoints to LiteRT / TFLite (FP32, FP16, dynamic INT8, static INT8).

Ported from the P6 model conversion pipeline and adapted to main's native checkpoint
and WebDataset shard formats:
- Loads main checkpoints (best.pt / last.pt with config + meta.labels)
  or standalone timm checkpoints (model_name + class_to_idx).
- Optionally slices excluded species from the classifier head (none by default;
  preserves all 67 classes unless exclude_classes is explicitly specified).
- Wraps model in NHWC layout [B, H, W, 3] -> [B, K] raw logits.
- Exports FP32 baseline via litert_torch.
- Quantizes to FP16 (float_casting), dynamic-range INT8 (dynamic_wi8_afp32),
  and static INT8 (static_wi8_ai8 calibrated strictly on the train split).
- Records SHA-256 digests, file sizes, and TFLite operator inventory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from torch import nn

from grzybobranie_ml import train as tr
from grzybobranie_ml import train_data as td

logger = logging.getLogger("grzybobranie_ml.export_tflite")

DEFAULT_SHARDS_DIR = Path("data/shards")
DEFAULT_LABELS_PATH = Path("data/splits/labels.json")
MOBILE_SIZE_LIMIT_MB = 20.0


def _require_export_deps() -> tuple[Any, Any, Any, Any, Any]:
    """Lazily import optional LiteRT export & quantization dependencies."""
    try:
        import ai_edge_litert
        import ai_edge_quantizer as aeq
        import litert_torch
        from ai_edge_quantizer import qtyping
        from ai_edge_quantizer.utils import tfl_flatbuffer_utils
    except ImportError as exc:
        raise ImportError(
            "TFLite export requires optional export dependencies: "
            "litert-torch, ai-edge-litert, ai-edge-quantizer "
            "(install via pip install -e '.[export]' or run in an export venv)."
        ) from exc
    return ai_edge_litert, aeq, litert_torch, qtyping, tfl_flatbuffer_utils


def _require_litert_interpreter() -> Any:
    """Lazily import the LiteRT TFLite interpreter."""
    try:
        import ai_edge_litert.interpreter as tflite
    except ImportError as exc:
        raise ImportError(
            "TFLite inference requires ai-edge-litert "
            "(install via pip install -e '.[export]' or run in an export venv)."
        ) from exc
    return tflite


class NHWCWrapper(nn.Module):
    """Wrapper module that takes NHWC [B, H, W, 3] input and passes NCHW to the inner model."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_nchw = x.permute(0, 3, 1, 2)
        return self.model(x_nchw)


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def inspect_tflite_operators(model_path: str | Path) -> list[str]:
    """Inspect and return sorted unique operator names from a TFLite flatbuffer."""
    _, _, _, _, tfl_flatbuffer_utils = _require_export_deps()
    import ai_edge_litert.schema_py_generated as schema

    op_code_map = {
        v: k for k, v in schema.BuiltinOperator.__dict__.items() if isinstance(v, int)
    }
    model = tfl_flatbuffer_utils.read_model(str(model_path))
    op_names: set[str] = set()
    for op_code in model.operatorCodes:
        builtin = op_code.builtinCode
        name = op_code_map.get(builtin)
        if name is None:
            name_obj = tfl_flatbuffer_utils.TFL_OP_CODE_TO_NAME.get(builtin, str(builtin))
            name = getattr(name_obj, "value", str(name_obj))
        op_names.add(str(name))
    return sorted(op_names)


def _disable_fused_attention(model: nn.Module) -> int:
    """Disable PyTorch SDPA fast-path (fused_attn) for accurate LiteRT lowering."""
    disabled = 0
    for mod in model.modules():
        if getattr(mod, "fused_attn", False):
            mod.fused_attn = False
            disabled += 1
    if disabled > 0:
        logger.info(
            "Disabled fused_attn on %d attention modules to preserve LiteRT parity.",
            disabled,
        )
    return disabled


def _slice_classifier_head(model: nn.Module, keep_indices: list[int]) -> None:
    """Slice a timm model's linear classifier head to keep_indices."""
    head = model.get_classifier()
    if not isinstance(head, nn.Linear):
        raise TypeError(
            f"Cannot slice non-Linear classifier head ({type(head).__name__})."
        )
    idx_tensor = torch.tensor(keep_indices, dtype=torch.long)
    sliced_w = head.weight.data.index_select(0, idx_tensor).clone()
    sliced_b = (
        head.bias.data.index_select(0, idx_tensor).clone()
        if head.bias is not None
        else None
    )
    model.reset_classifier(len(keep_indices))
    new_head = model.get_classifier()
    new_head.weight.data.copy_(sliced_w)
    if sliced_b is not None and new_head.bias is not None:
        new_head.bias.data.copy_(sliced_b)
    model.eval()


def load_and_prepare_model(
    checkpoint_path: str | Path,
    *,
    exclude_classes: Sequence[str] = (),
    use_ema: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load checkpoint, optionally slice excluded classes, and wrap in NHWC."""
    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_p}")

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)

    # Support both main's native checkpoint format and legacy/worktree format.
    if "config" in ckpt and "meta" in ckpt:
        cfg = ckpt["config"]
        meta_ck = ckpt["meta"]
        labels: list[str] = list(meta_ck["labels"])
        class_to_idx = {name: i for i, name in enumerate(labels)}
        num_classes = len(labels)
        input_size = int(cfg["data"]["image_size"])
        mcfg = dict(cfg["model"], pretrained=False)
        model_name = str(mcfg["name"])
        model, norm = tr.build_model(mcfg, num_classes)
        # In main's best.pt, ckpt["model"] already holds the best variant (usually EMA).
        # In last.pt, ckpt["ema"] holds EMA weights if present.
        if use_ema and ckpt.get("ema"):
            state = ckpt["ema"]
        else:
            state = ckpt["model"]
        model.load_state_dict(state)
    else:
        model_name = str(ckpt.get("model_name", "tf_efficientnetv2_s.in21k_ft_in1k"))
        input_size = int(ckpt.get("input_size", 256))
        class_to_idx = dict(ckpt.get("class_to_idx", {}))
        num_classes = len(class_to_idx)
        norm = ckpt.get("normalization", {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]})
        model = timm.create_model(model_name, num_classes=num_classes, pretrained=False)
        state = (
            ckpt["ema_state_dict"]
            if (use_ema and ckpt.get("ema_state_dict") is not None)
            else ckpt["model_state_dict"]
        )
        model.load_state_dict(state)

    model.eval()

    excluded = [c for c in exclude_classes if c in class_to_idx]
    if excluded:
        excluded_set = set(excluded)
        ordered = sorted(class_to_idx.items(), key=lambda kv: kv[1])
        keep_pairs = [(c, idx) for c, idx in ordered if c not in excluded_set]
        keep_indices = [idx for _, idx in keep_pairs]
        _slice_classifier_head(model, keep_indices)
        active_classes = [c for c, _ in keep_pairs]
        active_class_to_idx = {c: i for i, c in enumerate(active_classes)}
        active_idx_to_class = {i: c for i, c in enumerate(active_classes)}
        logger.info(
            "Sliced out %d class(es) (%s); classifier now outputs %d classes.",
            len(excluded),
            ", ".join(excluded),
            len(active_classes),
        )
    else:
        active_classes = sorted(class_to_idx.keys(), key=lambda c: class_to_idx[c])
        active_class_to_idx = dict(class_to_idx)
        active_idx_to_class = {idx: c for c, idx in class_to_idx.items()}

    wrapped_model = NHWCWrapper(model).eval()
    _disable_fused_attention(wrapped_model)

    meta = {
        "model_name": model_name,
        "input_size": input_size,
        "normalization": norm,
        "active_classes": active_classes,
        "class_to_idx": active_class_to_idx,
        "idx_to_class": active_idx_to_class,
        "excluded_classes": excluded,
        "checkpoint_sha256": compute_file_sha256(ckpt_p),
    }
    return wrapped_model, meta


def export_fp32(
    wrapped_model: nn.Module,
    input_size: int = 256,
    output_path: str | Path = Path("model_fp32.tflite"),
) -> Path:
    """Export wrapped PyTorch model to standard FP32 TFLite via litert_torch."""
    _, _, litert_torch, _, _ = _require_export_deps()
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    _disable_fused_attention(wrapped_model)

    dummy_nhwc = torch.randn(1, input_size, input_size, 3, dtype=torch.float32)
    logger.info("Converting PyTorch model to FP32 TFLite at %s...", out_p)
    edge_model = litert_torch.convert(wrapped_model, (dummy_nhwc,))
    edge_model.export(str(out_p))

    logger.info(
        "Exported FP32 TFLite: %s (%.2f MB)",
        out_p,
        out_p.stat().st_size / (1024 * 1024),
    )
    return out_p


def quantize_fp16(
    fp32_tflite_path: str | Path,
    output_path: str | Path = Path("model_fp16.tflite"),
) -> Path:
    """Quantize FP32 TFLite model to FP16 weights via ai_edge_quantizer float_casting."""
    _, aeq, _, qtyping, _ = _require_export_deps()
    in_p = Path(fp32_tflite_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Quantizing FP32 model %s to FP16 -> %s...", in_p, out_p)
    qt = aeq.Quantizer(str(in_p))
    cfg = qtyping.OpQuantizationConfig(
        weight_tensor_config=qtyping.TensorQuantizationConfig(
            num_bits=16, dtype=qtyping.TensorDataType.FLOAT
        ),
        compute_precision=qtyping.ComputePrecision.FLOAT,
        explicit_dequantize=True,
    )
    for op_name in [
        qtyping.TFLOperationName.CONV_2D,
        qtyping.TFLOperationName.DEPTHWISE_CONV_2D,
        qtyping.TFLOperationName.FULLY_CONNECTED,
    ]:
        qt.update_quantization_recipe(
            regex=".*",
            operation_name=op_name,
            op_config=cfg,
            algorithm_key="float_casting",
        )

    qt.quantize(serialize_to_path=str(out_p))
    logger.info(
        "Exported FP16 TFLite: %s (%.2f MB)",
        out_p,
        out_p.stat().st_size / (1024 * 1024),
    )
    return out_p


def quantize_dynamic_int8(
    fp32_tflite_path: str | Path,
    output_path: str | Path = Path("model_dynamic_int8.tflite"),
) -> Path:
    """Quantize FP32 TFLite model to dynamic-range INT8 weights (float32 activations)."""
    _, aeq, _, _, _ = _require_export_deps()
    in_p = Path(fp32_tflite_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Quantizing FP32 model %s to dynamic INT8 -> %s...", in_p, out_p)
    qt = aeq.Quantizer(str(in_p), aeq.recipe.dynamic_wi8_afp32())
    qt.quantize(serialize_to_path=str(out_p))
    logger.info(
        "Exported dynamic INT8 TFLite: %s (%.2f MB)",
        out_p,
        out_p.stat().st_size / (1024 * 1024),
    )
    return out_p


def collect_train_calibration_samples(
    shards_dir: str | Path,
    labels_path: str | Path,
    *,
    num_samples: int = 200,
    input_size: int = 256,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
    exact_p1: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Deterministically sample NHWC float32 calibration inputs strictly from the train split."""
    shards = td.load_shard_index(Path(shards_dir), Path(labels_path))
    train_shards = shards.shards["train"]
    n_available = int(shards.samples["train"])
    if n_available == 0:
        raise ValueError(f"No training samples found in {shards_dir}")

    n_target = min(num_samples, n_available)
    target_indices = set(np.linspace(0, n_available - 1, n_target, dtype=int).tolist())
    max_idx = max(target_indices)

    tf = td.EvalTransform(
        size=input_size,
        mean=list(mean),
        std=list(std),
        exact_p1=exact_p1,
    )
    calib_data: list[dict[str, np.ndarray]] = []
    global_idx = 0
    for shard_path in train_shards:
        for sample in td.iter_tar_samples(shard_path):
            if global_idx in target_indices:
                img = td.decode(sample["jpg"])
                tensor = tf(img)
                nhwc = tensor.permute(1, 2, 0).unsqueeze(0).numpy().astype(np.float32)
                calib_data.append({"args_0": nhwc})
                if len(calib_data) >= n_target:
                    return calib_data
            global_idx += 1
            if global_idx > max_idx:
                return calib_data
    return calib_data


def quantize_int8(
    fp32_tflite_path: str | Path,
    *,
    shards_dir: str | Path = DEFAULT_SHARDS_DIR,
    labels_path: str | Path = DEFAULT_LABELS_PATH,
    output_path: str | Path = Path("model_int8.tflite"),
    num_calib_samples: int = 200,
    input_size: int = 256,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
    exact_p1: bool = False,
) -> Path:
    """Quantize FP32 TFLite model to full static INT8 using training split samples strictly."""
    _, aeq, _, _, _ = _require_export_deps()
    in_p = Path(fp32_tflite_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Preparing %d calibration samples from train shards in %s...",
        num_calib_samples,
        shards_dir,
    )
    calib_data = collect_train_calibration_samples(
        shards_dir=shards_dir,
        labels_path=labels_path,
        num_samples=num_calib_samples,
        input_size=input_size,
        mean=mean,
        std=std,
        exact_p1=exact_p1,
    )

    logger.info(
        "Running INT8 static calibration on %d samples with recipe static_wi8_ai8...",
        len(calib_data),
    )
    qt = aeq.Quantizer(str(in_p), aeq.recipe.static_wi8_ai8())
    calib_results = qt.calibrate({"serving_default": calib_data})
    qt.quantize(calib_results, serialize_to_path=str(out_p))

    logger.info(
        "Exported INT8 TFLite: %s (%.2f MB)",
        out_p,
        out_p.stat().st_size / (1024 * 1024),
    )
    return out_p


class TFLiteRunner:
    """Unified inference runner for FP32, FP16, dynamic INT8, and static INT8 TFLite models."""

    def __init__(
        self,
        model_path: str | Path,
        num_threads: int = 4,
        *,
        interpreter_cls: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"TFLite model not found: {self.model_path}")

        if interpreter_cls is None:
            tflite = _require_litert_interpreter()
            interpreter_cls = tflite.Interpreter

        self.interpreter = interpreter_cls(
            model_path=str(self.model_path),
            num_threads=num_threads,
        )
        self.interpreter.allocate_tensors()
        self.in_details = self.interpreter.get_input_details()[0]
        self.out_details = self.interpreter.get_output_details()[0]

        self.in_is_int8 = self.in_details["dtype"] == np.int8
        self.out_is_int8 = self.out_details["dtype"] == np.int8

        if self.in_is_int8:
            qp = self.in_details.get("quantization_parameters", {})
            self.scale_in = float(qp["scales"][0]) if len(qp.get("scales", [])) > 0 else 1.0
            self.zp_in = int(qp["zero_points"][0]) if len(qp.get("zero_points", [])) > 0 else 0

        if self.out_is_int8:
            qp = self.out_details.get("quantization_parameters", {})
            self.scale_out = float(qp["scales"][0]) if len(qp.get("scales", [])) > 0 else 1.0
            self.zp_out = int(qp["zero_points"][0]) if len(qp.get("zero_points", [])) > 0 else 0

    def predict_single(self, nhwc_float32: np.ndarray) -> np.ndarray:
        """Run inference on a single image [1, H, W, 3] or [H, W, 3] float32, returning [K] logits."""
        if nhwc_float32.ndim == 3:
            nhwc_float32 = np.expand_dims(nhwc_float32, 0)

        if self.in_is_int8:
            q_in = np.clip(
                np.round(nhwc_float32 / self.scale_in) + self.zp_in,
                -128,
                127,
            ).astype(np.int8)
            self.interpreter.set_tensor(self.in_details["index"], q_in)
        else:
            self.interpreter.set_tensor(
                self.in_details["index"], nhwc_float32.astype(np.float32)
            )

        self.interpreter.invoke()
        raw_out = self.interpreter.get_tensor(self.out_details["index"])

        if self.out_is_int8:
            dequant = (raw_out.astype(np.float32) - self.zp_out) * self.scale_out
            return dequant[0]
        return raw_out[0].astype(np.float32)

    def predict_batch(self, nhwc_batch: np.ndarray) -> np.ndarray:
        """Run inference on batch [B, H, W, 3] float32, returning [B, K] logits."""
        if nhwc_batch.ndim == 3:
            nhwc_batch = np.expand_dims(nhwc_batch, 0)
        b = nhwc_batch.shape[0]
        results = [self.predict_single(nhwc_batch[i : i + 1]) for i in range(b)]
        return np.stack(results, axis=0)


def _default_model_prefix(model_name: str, input_size: int) -> str:
    base = model_name.split(".")[0].replace("/", "_")
    return f"{base}_r{input_size}"


def export_all_models(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    shards_dir: str | Path = DEFAULT_SHARDS_DIR,
    labels_path: str | Path = DEFAULT_LABELS_PATH,
    num_calib_samples: int = 200,
    model_prefix: str | None = None,
    exclude_classes: Sequence[str] = (),
    include_dynamic_int8: bool = True,
    include_static_int8: bool = True,
    exact_p1: bool = False,
) -> dict[str, Any]:
    """Export FP32, FP16, and optional dynamic/static INT8 TFLite models + manifest."""
    ai_edge_litert, _, litert_torch, _, _ = _require_export_deps()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wrapped_model, meta = load_and_prepare_model(
        checkpoint_path, exclude_classes=exclude_classes
    )
    input_size = meta["input_size"]
    norm = meta["normalization"]
    prefix = model_prefix or _default_model_prefix(meta["model_name"], input_size)

    exported: list[tuple[str, Path]] = []

    fp32_path = out_dir / f"{prefix}_fp32.tflite"
    export_fp32(wrapped_model, input_size=input_size, output_path=fp32_path)
    exported.append(("fp32", fp32_path))

    fp16_path = out_dir / f"{prefix}_fp16.tflite"
    quantize_fp16(fp32_path, output_path=fp16_path)
    exported.append(("fp16", fp16_path))

    if include_dynamic_int8:
        dyn_path = out_dir / f"{prefix}_dynamic_int8.tflite"
        quantize_dynamic_int8(fp32_path, output_path=dyn_path)
        exported.append(("dynamic_int8", dyn_path))

    if include_static_int8:
        int8_path = out_dir / f"{prefix}_int8.tflite"
        quantize_int8(
            fp32_path,
            shards_dir=shards_dir,
            labels_path=labels_path,
            output_path=int8_path,
            num_calib_samples=num_calib_samples,
            input_size=input_size,
            mean=norm["mean"],
            std=norm["std"],
            exact_p1=exact_p1,
        )
        exported.append(("int8", int8_path))

    models_info: dict[str, Any] = {}
    for name, path in exported:
        size_bytes = path.stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        sha256 = compute_file_sha256(path)
        ops = inspect_tflite_operators(path)
        models_info[name] = {
            "path": str(path),
            "filename": path.name,
            "size_bytes": size_bytes,
            "size_mb": round(size_mb, 2),
            "within_mobile_limit_20mb": bool(size_mb <= MOBILE_SIZE_LIMIT_MB),
            "sha256": sha256,
            "operators": ops,
        }
        logger.info(
            "Model %s: %s (%.2f MB, <=20MB: %s, SHA256: %s)",
            name.upper(),
            path.name,
            size_mb,
            size_mb <= MOBILE_SIZE_LIMIT_MB,
            sha256[:12],
        )

    export_manifest = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "model_name": meta["model_name"],
        "input_size": input_size,
        "normalization": norm,
        "excluded_classes": meta["excluded_classes"],
        "active_classes_count": len(meta["active_classes"]),
        "active_classes": meta["active_classes"],
        "models": models_info,
        "litert_torch_version": getattr(litert_torch, "__version__", "unknown"),
        "ai_edge_litert_version": getattr(ai_edge_litert, "__version__", "unknown"),
    }

    manifest_file = out_dir / "export_manifest.json"
    manifest_file.write_text(json.dumps(export_manifest, indent=2), encoding="utf-8")
    logger.info("Saved export manifest to %s", manifest_file)
    return export_manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export PyTorch checkpoint to LiteRT / TFLite (FP32, FP16, dynamic INT8, static INT8)."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Model checkpoint path (.pt)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for .tflite & manifest")
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR, help="Shards dir for train INT8 calibration")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH, help="Labels JSON path")
    parser.add_argument("--num-calib", type=int, default=200, help="Number of train samples for static INT8 calibration")
    parser.add_argument("--model-prefix", type=str, default=None, help="Output TFLite filename prefix")
    parser.add_argument("--exclude-classes", nargs="*", default=[], help="Optional class slugs to slice out")
    parser.add_argument("--skip-dynamic-int8", action="store_true", help="Skip dynamic-range INT8 export")
    parser.add_argument("--skip-static-int8", action="store_true", help="Skip static INT8 export")
    parser.add_argument("--exact-p1", action="store_true", help="Use exact P1 area resize for calibration")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    export_all_models(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        shards_dir=args.shards_dir,
        labels_path=args.labels,
        num_calib_samples=args.num_calib,
        model_prefix=args.model_prefix,
        exclude_classes=args.exclude_classes,
        include_dynamic_int8=not args.skip_dynamic_int8,
        include_static_int8=not args.skip_static_int8,
        exact_p1=args.exact_p1,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
