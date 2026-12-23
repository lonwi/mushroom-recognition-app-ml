"""Unit tests for export_tflite (works with or without optional LiteRT deps)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import timm
import torch
from torch import nn

from grzybobranie_ml import export_tflite as et


class _DummyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fused_attn = True


class _DummyInterpreter:
    """Mock LiteRT Interpreter supporting float32 or int8 input/output."""

    def __init__(
        self,
        model_path: str,
        num_threads: int = 4,
        *,
        in_dtype: Any = np.float32,
        out_dtype: Any = np.float32,
    ) -> None:
        self.model_path = model_path
        self.num_threads = num_threads
        self.in_dtype = in_dtype
        self.out_dtype = out_dtype
        self.last_input: np.ndarray | None = None

    def allocate_tensors(self) -> None:
        return None

    def get_input_details(self) -> list[dict[str, Any]]:
        d: dict[str, Any] = {"index": 0, "dtype": self.in_dtype}
        if self.in_dtype == np.int8:
            d["quantization_parameters"] = {"scales": np.array([0.05]), "zero_points": np.array([0])}
        return [d]

    def get_output_details(self) -> list[dict[str, Any]]:
        d: dict[str, Any] = {"index": 1, "dtype": self.out_dtype}
        if self.out_dtype == np.int8:
            d["quantization_parameters"] = {"scales": np.array([0.1]), "zero_points": np.array([-2])}
        return [d]

    def set_tensor(self, idx: int, val: np.ndarray) -> None:
        assert idx == 0
        self.last_input = val

    def invoke(self) -> None:
        return None

    def get_tensor(self, idx: int) -> np.ndarray:
        assert idx == 1
        assert self.last_input is not None
        if self.out_dtype == np.int8:
            return np.array([[8, -12, 3]], dtype=np.int8)
        s = float(np.mean(self.last_input))
        return np.array([[s, s + 1.0, s - 1.0]], dtype=np.float32)


def test_nhwc_wrapper_permutes_input() -> None:
    inner = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 5),
    ).eval()
    wrapped = et.NHWCWrapper(inner).eval()
    x_nhwc = torch.randn(2, 16, 16, 3)
    with torch.no_grad():
        out_w = wrapped(x_nhwc)
        out_i = inner(x_nhwc.permute(0, 3, 1, 2))
    assert out_w.shape == (2, 5)
    assert torch.allclose(out_w, out_i, atol=1e-6)


def test_compute_file_sha256_and_prefix(tmp_path: Path) -> None:
    f = tmp_path / "sample.bin"
    f.write_bytes(b"grzybobranie")
    digest = et.compute_file_sha256(f)
    assert len(digest) == 64
    assert et._default_model_prefix("tf_efficientnetv2_s.in21k_ft_in1k", 256) == "tf_efficientnetv2_s_r256"


def test_disable_fused_attention() -> None:
    net = nn.Sequential(_DummyAttention(), nn.Identity(), _DummyAttention())
    n = et._disable_fused_attention(net)
    assert n == 2
    assert all(not getattr(m, "fused_attn", False) for m in net.modules())


def test_load_and_prepare_model_main_checkpoint_and_slice(tmp_path: Path) -> None:
    labels = ["amanita_phalloides", "amanita_verna", "boletus_edulis", "cantharellus_cibarius"]
    mcfg = {
        "name": "resnet18",
        "pretrained": False,
        "drop_rate": 0.0,
        "drop_path_rate": 0.0,
        "normalization": "p1",
    }
    base = timm.create_model("resnet18", pretrained=False, num_classes=len(labels)).eval()
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "model": base.state_dict(),
            "config": {"model": mcfg, "data": {"image_size": 64}},
            "meta": {"labels": labels},
        },
        ckpt_path,
    )

    wrapped_full, meta_full = et.load_and_prepare_model(ckpt_path)
    assert meta_full["active_classes"] == labels
    assert meta_full["excluded_classes"] == []
    x = torch.randn(1, 64, 64, 3)
    with torch.no_grad():
        logits_full = wrapped_full(x)
    assert logits_full.shape == (1, 4)

    wrapped_sliced, meta_sliced = et.load_and_prepare_model(
        ckpt_path, exclude_classes=["amanita_verna"]
    )
    assert meta_sliced["active_classes"] == [
        "amanita_phalloides",
        "boletus_edulis",
        "cantharellus_cibarius",
    ]
    assert meta_sliced["excluded_classes"] == ["amanita_verna"]
    with torch.no_grad():
        logits_sliced = wrapped_sliced(x)
    assert logits_sliced.shape == (1, 3)
    expected = torch.cat([logits_full[:, :1], logits_full[:, 2:]], dim=1)
    assert torch.allclose(logits_sliced, expected, atol=1e-5)


def test_tflite_runner_float_and_int8(tmp_path: Path) -> None:
    model_file = tmp_path / "dummy.tflite"
    model_file.write_bytes(b"TFL3")

    runner_fp = et.TFLiteRunner(model_file, interpreter_cls=_DummyInterpreter)
    batch = np.ones((2, 8, 8, 3), dtype=np.float32) * 0.5
    out_fp = runner_fp.predict_batch(batch)
    assert out_fp.shape == (2, 3)
    assert np.allclose(out_fp[0], [0.5, 1.5, -0.5], atol=1e-5)

    def _int8_interp(model_path: str, num_threads: int = 4) -> _DummyInterpreter:
        return _DummyInterpreter(model_path, num_threads, in_dtype=np.int8, out_dtype=np.int8)

    runner_i8 = et.TFLiteRunner(model_file, interpreter_cls=_int8_interp)
    out_i8 = runner_i8.predict_single(np.zeros((8, 8, 3), dtype=np.float32))
    # dequant = (raw - (-2)) * 0.1 = ([10, -10, 5]) * 0.1
    assert np.allclose(out_i8, [1.0, -1.0, 0.5], atol=1e-5)


def test_tflite_runner_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        et.TFLiteRunner(tmp_path / "missing.tflite", interpreter_cls=_DummyInterpreter)
