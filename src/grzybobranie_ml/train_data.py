"""Streaming loader for the WebDataset shards written by ``pack_shards``.

Only the standard library ``tarfile`` is used (no ``webdataset`` dependency):

* ``load_shard_index`` reads ``shards.json`` + ``labels.json`` and checks that the
  frozen, alphabetical label order matches (K is taken from ``labels.json``).
* ``ShardStream`` is a ``torch.utils.data.IterableDataset``. Every epoch the
  shard list is shuffled with ``random.Random(f"{seed}:{epoch}:{round}")`` and
  split across DataLoader workers (``shards[worker::n_workers]``). Each worker
  keeps a shuffle buffer of raw samples (JPEG bytes) and decodes only on emit.
* Transforms follow the P1 baseline chain (``docs/prompty.md`` P3): box resize to
  width 448, box resize to N x N (stretch, no crop), uint8 with half-up rounding,
  then ``/127.5 - 1`` (or the backbone mean/std). The box filter is a vectorised
  copy of the P1 reference (``preprocess.resize_box``), not Pillow's BOX filter. Train-time augmentation happens
  before that chain (random crop of the source photo, flip) or is consistent
  with it (light colour jitter / blur on the uint8 image). Optional (off by default, so the
  224 px baseline is unchanged): JPEG recompression of the source crop (before the resize,
  the order in which a phone photo is recompressed and then resized) and a small rotation
  after the resize with reflected borders (no black corners).
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import math
import random
import tarfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import IterableDataset, get_worker_info

SPLITS = ("train", "val", "test")
P1_WIDTH = 448


class ShardIndexError(RuntimeError):
    """``shards.json`` / ``labels.json`` are missing or inconsistent."""


@dataclass(frozen=True)
class ShardSet:
    root: Path
    labels: list[str]
    index: dict[str, Any]
    shards: dict[str, list[Path]] = field(default_factory=dict)
    samples: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, list[int]] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return len(self.labels)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_labels(path: Path) -> list[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    classes = data["classes"] if isinstance(data, Mapping) else data
    if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
        raise ShardIndexError(f"{path}: 'classes' must be a list of strings")
    if classes != sorted(classes) or len(set(classes)) != len(classes):
        raise ShardIndexError(
            f"{path}: classes must be unique and alphabetical (frozen order)"
        )
    return classes


def load_shard_index(
    shards_dir: Path,
    labels_path: Path,
    *,
    expected_num_classes: int | None = None,
    hf_revision: str | None = None,
    verify_sha256: bool = False,
) -> ShardSet:
    shards_dir = Path(shards_dir)
    index_path = shards_dir / "shards.json"
    if not index_path.is_file():
        raise ShardIndexError(f"missing {index_path} (run pack_shards first)")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    labels = load_labels(labels_path)
    if index.get("labels") != labels:
        raise ShardIndexError(
            "shards.json labels differ from labels.json (frozen order)"
        )
    if index.get("labels_sha256") and index["labels_sha256"] != _sha256(
        Path(labels_path)
    ):
        raise ShardIndexError(
            "labels.json sha256 differs from the one recorded in shards.json"
        )
    if expected_num_classes is not None and len(labels) != expected_num_classes:
        raise ShardIndexError(
            f"expected K={expected_num_classes}, labels.json has {len(labels)}"
        )
    if hf_revision and index.get("hf_revision") not in (None, hf_revision):
        raise ShardIndexError(
            f"shards were built from {index.get('hf_revision')}, config expects {hf_revision}"
        )
    shards: dict[str, list[Path]] = {s: [] for s in SPLITS}
    samples = {s: 0 for s in SPLITS}
    counts = {s: [0] * len(labels) for s in SPLITS}
    for entry in index.get("shards", []):
        split = entry["split"]
        if split not in shards:
            continue
        path = shards_dir / split / entry["name"]
        if not path.is_file():
            raise ShardIndexError(f"missing shard {path}")
        if path.stat().st_size != entry["bytes"]:
            raise ShardIndexError(f"{path}: size differs from shards.json")
        if verify_sha256 and _sha256(path) != entry["sha256"]:
            raise ShardIndexError(f"{path}: sha256 differs from shards.json")
        shards[split].append(path)
        samples[split] += int(entry["samples"])
        cc = entry.get("class_counts") or []
        if len(cc) != len(labels):
            raise ShardIndexError(
                f"{path}: class_counts has {len(cc)} entries, K={len(labels)}"
            )
        counts[split] = [a + int(b) for a, b in zip(counts[split], cc, strict=True)]
    for split in SPLITS:
        shards[split].sort()
    return ShardSet(shards_dir, labels, index, shards, samples, counts)


# --------------------------------------------------------------------------- tar reading


def iter_tar_samples(path: Path) -> Iterator[dict[str, Any]]:
    """Yield ``{"key", "jpg", "cls", "meta"}`` from one shard (streaming read)."""
    cur_key: str | None = None
    cur: dict[str, bytes] = {}

    def emit() -> dict[str, Any]:
        if set(cur) != {"cls", "jpg", "json"}:
            raise ValueError(f"{path}: sample {cur_key} has members {sorted(cur)}")
        meta = json.loads(cur["json"])
        cls = int(cur["cls"])
        if meta.get("class_index") not in (None, cls):
            raise ValueError(
                f"{path}: {cur_key} .cls={cls} but json class_index differs"
            )
        return {"key": cur_key, "jpg": cur["jpg"], "cls": cls, "meta": meta}

    with tarfile.open(path, mode="r|") as tf:
        for member in tf:
            if not member.isreg():
                continue
            key, _, ext = member.name.rpartition(".")
            if key != cur_key:
                if cur_key is not None:
                    yield emit()
                cur_key, cur = key, {}
            fh = tf.extractfile(member)
            assert fh is not None
            cur[ext] = fh.read()
    if cur_key is not None:
        yield emit()


# --------------------------------------------------------------------------- transforms


@functools.lru_cache(maxsize=256)
def _area_weights(old: int, new: int) -> tuple[np.ndarray, np.ndarray]:
    """Banded weights of ``preprocess._resize_axis`` (same overlap / covered maths)."""
    scale = old / new
    rows: list[list[tuple[int, float]]] = []
    for index in range(new):
        start = index * scale
        end = (index + 1) * scale
        low = math.floor(start)
        high = min(max(math.ceil(end - 1e-12), low + 1), old)
        taps = []
        for source in range(low, high):
            overlap = min(end, source + 1.0) - max(start, float(source))
            if overlap > 0:
                taps.append((source, overlap))
        covered = sum(o for _, o in taps)
        rows.append([(src, o / covered) for src, o in taps])
    band = max(len(r) for r in rows)
    idx = np.zeros((new, band), dtype=np.int64)
    w = np.zeros((new, band), dtype=np.float64)
    for i, r in enumerate(rows):
        for j, (src, wt) in enumerate(r):
            idx[i, j], w[i, j] = src, wt
        idx[i, len(r) :] = r[0][0]
    return idx, w


def _area_axis(a: np.ndarray, new: int, axis: int) -> np.ndarray:
    """Exact area average along ``axis`` (vectorised ``preprocess._resize_axis``)."""
    old = a.shape[axis]
    if old == new:
        return a
    idx, w = _area_weights(old, new)
    w = w.astype(a.dtype, copy=False)
    if axis == 0:
        out = w[:, 0, None, None] * a[idx[:, 0]]
        for j in range(1, idx.shape[1]):
            out += w[:, j, None, None] * a[idx[:, j]]
        return out
    out = w[None, :, 0, None] * a[:, idx[:, 0]]
    for j in range(1, idx.shape[1]):
        out += w[None, :, j, None] * a[:, idx[:, j]]
    return out


def p1_resize_array(rgb: np.ndarray, size: int, dtype: type = np.float64) -> np.ndarray:
    """P1 baseline geometry on an RGB uint8 array, returned as rounded uint8.

    ``to_width`` 448 (height ``floor(h*448/w + 0.5)``), then ``to_size``
    ``size`` x ``size`` (stretch); box filter, height axis first, float64 between
    steps, ``half_up_uint8`` rounding. Matches ``preprocess.preprocess`` with
    ``EvalTransform.preprocessing()`` (see tests). Training uses ``float32``
    (faster; can differ by one grey level on rounding ties).
    """
    x = np.asarray(rgb, dtype=dtype)
    h, w = x.shape[:2]
    th = max(1, math.floor(h * P1_WIDTH / w + 0.5))
    if (h, w) != (th, P1_WIDTH):
        x = _area_axis(_area_axis(x, th, 0), P1_WIDTH, 1)
    if x.shape[:2] != (size, size):
        x = _area_axis(_area_axis(x, size, 0), size, 1)
    return np.clip(np.floor(x + 0.5), 0, 255).astype(np.uint8)


def p1_resize(image: Image.Image, size: int, dtype: type = np.float64) -> Image.Image:
    return Image.fromarray(
        p1_resize_array(np.asarray(image.convert("RGB")), size, dtype)
    )


def to_tensor(
    image: Image.Image, mean: Sequence[float], std: Sequence[float]
) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.uint8)
    t = torch.from_numpy(arr.copy()).permute(2, 0, 1).float()
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1) * 255.0
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1) * 255.0
    return (t - m) / s


@dataclass
class TrainAugment:
    size: int = 224
    mean: Sequence[float] = (0.5, 0.5, 0.5)
    std: Sequence[float] = (0.5, 0.5, 0.5)
    crop_scale: Sequence[float] = (0.35, 1.0)
    crop_ratio: Sequence[float] = (3 / 4, 4 / 3)
    hflip: float = 0.5
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.15
    blur_p: float = 0.1
    rotate_deg: float = 0.0  # max |angle| in degrees, uniform in [-d, d]
    rotate_p: float = 0.0  # probability of rotating (0 = off)
    jpeg_p: float = (
        0.0  # probability of JPEG recompression of the source crop (0 = off)
    )
    jpeg_quality: Sequence[int] = (40, 95)  # inclusive, uniform integer quality

    def _recompress(self, image: Image.Image, rng: random.Random) -> Image.Image:
        quality = rng.randint(int(self.jpeg_quality[0]), int(self.jpeg_quality[1]))
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out = Image.open(buf)
        out.load()
        return out

    def _rotate(self, image: Image.Image, rng: random.Random) -> Image.Image:
        angle = rng.uniform(-self.rotate_deg, self.rotate_deg)
        w, h = image.size
        # padding that keeps the rotated frame inside the reflected canvas
        t = math.radians(abs(angle))
        pad = math.ceil(max(w, h) * ((math.cos(t) + math.sin(t)) / 2 - 0.5)) + 2
        arr = np.pad(
            np.asarray(image), ((pad, pad), (pad, pad), (0, 0)), mode="reflect"
        )
        big = Image.fromarray(arr).rotate(angle, resample=Image.Resampling.BILINEAR)
        return big.crop((pad, pad, pad + w, pad + h))

    def _crop_box(
        self, w: int, h: int, rng: random.Random
    ) -> tuple[int, int, int, int]:
        area = w * h
        log_r = (math.log(self.crop_ratio[0]), math.log(self.crop_ratio[1]))
        for _ in range(10):
            target = area * rng.uniform(self.crop_scale[0], self.crop_scale[1])
            ratio = math.exp(rng.uniform(*log_r))
            cw = round(math.sqrt(target * ratio))
            ch = round(math.sqrt(target / ratio))
            if 0 < cw <= w and 0 < ch <= h:
                return rng.randint(0, w - cw), rng.randint(0, h - ch), cw, ch
        return 0, 0, w, h

    def __call__(self, image: Image.Image, rng: random.Random) -> torch.Tensor:
        x, y, cw, ch = self._crop_box(*image.size, rng)
        image = image.crop((x, y, x + cw, y + ch))
        if self.jpeg_p > 0 and rng.random() < self.jpeg_p:
            image = self._recompress(image, rng)
        image = p1_resize(image, self.size, np.float32)
        if rng.random() < self.hflip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.rotate_p > 0 and self.rotate_deg > 0 and rng.random() < self.rotate_p:
            image = self._rotate(image, rng)
        for enh, amount in (
            (ImageEnhance.Brightness, self.brightness),
            (ImageEnhance.Contrast, self.contrast),
            (ImageEnhance.Color, self.saturation),
        ):
            if amount > 0:
                image = enh(image).enhance(rng.uniform(1 - amount, 1 + amount))
        if self.blur_p > 0 and rng.random() < self.blur_p:
            image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.2)))
        return to_tensor(image, self.mean, self.std)


@dataclass
class EvalTransform:
    size: int = 224
    mean: Sequence[float] = (0.5, 0.5, 0.5)
    std: Sequence[float] = (0.5, 0.5, 0.5)
    exact_p1: bool = False
    float32: bool = (
        False  # faster per-epoch validation; <= 1 grey level on rounding ties
    )

    def preprocessing(self) -> dict[str, Any]:
        """The manifest ``preprocessing`` object this transform implements."""
        return {
            "inputSize": {"width": self.size, "height": self.size},
            "exifOrientation": "apply",
            "colorOrder": "RGB",
            "resize": {
                "steps": [
                    {
                        "op": "to_width",
                        "value": P1_WIDTH,
                        "filter": "box",
                        "antialias": True,
                    },
                    {"op": "to_size", "filter": "box", "antialias": True},
                ]
            },
            "crop": "none_stretch",
            "rounding": "half_up_uint8",
            "normalization": {
                "type": "mean_std",
                "mean": [round(m * 255, 6) for m in self.mean],
                "std": [round(s * 255, 6) for s in self.std],
            },
        }

    def __call__(
        self, image: Image.Image, rng: random.Random | None = None
    ) -> torch.Tensor:
        if self.exact_p1:
            from grzybobranie_ml.preprocess import preprocess

            out = preprocess(image, self.preprocessing(), layout="CHW")["float"]
            return torch.from_numpy(np.ascontiguousarray(out))
        return to_tensor(
            p1_resize(image, self.size), self.mean, self.std
        )  # same math, vectorised


def decode(jpg: bytes) -> Image.Image:
    with Image.open(io.BytesIO(jpg)) as im:
        return im.convert("RGB")


# --------------------------------------------------------------------------- dataset


class ShardStream(IterableDataset):
    """Iterates ``(image, label, key, observation_id)`` over shards of one split."""

    def __init__(
        self,
        shards: Sequence[Path],
        transform: Any,
        *,
        shuffle: bool,
        shuffle_buffer: int = 1000,
        seed: int = 0,
        label_map: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.shards = [Path(p) for p in shards]
        self.transform = transform
        self.shuffle = shuffle
        self.shuffle_buffer = max(1, int(shuffle_buffer)) if shuffle else 1
        self.seed = seed
        self.label_map = tuple(int(i) for i in label_map) if label_map is not None else None
        self.epoch = 0
        self.round = 0

    def set_epoch(self, epoch: int, round_: int = 0) -> None:
        """Call before creating the DataLoader iterator (workers are not persistent)."""
        self.epoch = epoch
        self.round = round_

    def _my_shards(self) -> tuple[list[Path], random.Random]:
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        order = list(self.shards)
        if self.shuffle:
            random.Random(f"{self.seed}:{self.epoch}:{self.round}").shuffle(order)
        rng = random.Random(f"{self.seed}:{self.epoch}:{self.round}:w{wid}")
        return order[wid::nw], rng

    def _samples(
        self, shards: list[Path], rng: random.Random
    ) -> Iterator[dict[str, Any]]:
        if not self.shuffle:
            for p in shards:
                yield from iter_tar_samples(p)
            return
        buf: list[dict[str, Any]] = []
        for p in shards:
            for s in iter_tar_samples(p):
                if len(buf) < self.shuffle_buffer:
                    buf.append(s)
                    continue
                i = rng.randrange(len(buf))
                buf[i], s = s, buf[i]
                yield s
        rng.shuffle(buf)
        yield from buf

    def __iter__(self) -> Iterator[tuple[torch.Tensor, int, str, str]]:
        shards, rng = self._my_shards()
        lmap = self.label_map
        for s in self._samples(shards, rng):
            img = self.transform(decode(s["jpg"]), rng)
            cls = lmap[s["cls"]] if lmap is not None else s["cls"]
            yield img, cls, s["key"], str(s["meta"].get("observation_id", ""))


def class_weights(counts: Sequence[int], power: float = 0.5) -> list[float]:
    """Per-class loss weights ``n_c^-power``, scaled so the train-set mean weight is 1."""
    n = np.asarray(counts, dtype=np.float64)
    if np.any(n <= 0):
        raise ValueError("every class needs at least one training sample")
    w = n**-power
    w *= n.sum() / float((n * w).sum())
    return [float(x) for x in w]
