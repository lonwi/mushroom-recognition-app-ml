"""pack_shards: split manifest + local JPEGs -> deterministic WebDataset tar shards.

Implements DATA_CONTRACT.md §6. Uses only the standard library for the tar layer.

* JPEG bytes are copied unchanged; their SHA-256 is verified against the manifest first.
* ``__key__`` = ``original_sha256``; members per sample are ``.cls``, ``.jpg``, ``.json``.
* Per split, keys are sorted by ``original_sha256`` and then shuffled with
  ``random.Random(f"{seed}:{split}")``. The seed is an explicit, documented constant that is
  written to ``shards.json``. It is deliberately NOT derived from the secret split salt, so
  shard bytes never depend on a secret and anybody can reproduce them from the same inputs.
* Tar headers are fixed (``mtime=0``, ``uid=gid=0``, ``mode=0o644``, USTAR), so the same
  inputs and seed give byte-identical shards.
* Output is built in a staging directory and moved into place only when every sample verified.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import shutil
import sys
import tarfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_VERSION = "pack_shards.v1"
SPLITS: tuple[str, ...] = ("train", "val", "test")
DEFAULT_SEED = 20261128
TRAIN_SHARD_BYTES = 512 * 1024 * 1024
EVAL_SHARD_BYTES = 128 * 1024 * 1024
MEMBER_ORDER: tuple[str, ...] = ("cls", "jpg", "json")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
NEEDED_COLUMNS = (
    "path",
    "sha256",
    "original_sha256",
    "species_slug",
    "class_index",
    "split",
    "set",
    "observation_id",
    "license",
    "license_spdx",
)
EXAMPLES = 20
_BLOCK = tarfile.BLOCKSIZE


class PackError(RuntimeError):
    """Fatal problem with inputs, outputs or image bytes."""


@dataclass
class Sample:
    key: str
    path: str
    sha256: str
    class_index: int
    meta: dict[str, Any]


@dataclass
class PackResult:
    ok: bool
    index: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, list[str]] = field(default_factory=dict)


def is_windows_mount(path: str | Path) -> bool:
    """True for paths under /mnt/<x> (WSL view of a Windows drive), after resolving."""
    resolved = str(Path(path).expanduser().resolve())
    return resolved == "/mnt" or resolved.startswith("/mnt/")


def check_output_dir(out_dir: Path, *, overwrite: bool) -> None:
    if is_windows_mount(out_dir):
        raise PackError(
            f"refusing to write shards under {out_dir}: /mnt/* is a Windows drive. "
            "Use a path on the Linux (ext4) filesystem."
        )
    existing = [
        p
        for p in (*(out_dir / s for s in SPLITS), out_dir / "shards.json")
        if p.exists()
    ]
    if existing and not overwrite:
        raise PackError(
            f"output already exists ({existing[0]}); pass --overwrite to replace it"
        )


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_labels(path: Path) -> list[str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    classes = doc["classes"] if isinstance(doc, dict) else doc
    if not classes or len(set(classes)) != len(classes):
        raise PackError(f"{path}: empty or duplicated class list")
    if list(classes) != sorted(classes):
        raise PackError(
            f"{path}: classes must be alphabetical by species_slug (frozen contract)"
        )
    return list(classes)


def load_samples(
    manifest_path: Path, labels: Sequence[str]
) -> tuple[dict[str, list[Sample]], dict[str, Any]]:
    """Read the split manifest; return samples per split plus validation findings."""
    import pyarrow.parquet as pq

    schema = set(pq.read_schema(manifest_path).names)
    missing = [c for c in NEEDED_COLUMNS if c not in schema]
    if missing:
        raise PackError(f"{manifest_path}: missing columns {missing}")
    rows = pq.read_table(manifest_path, columns=list(NEEDED_COLUMNS)).to_pylist()
    index_of = {s: i for i, s in enumerate(labels)}
    errors: dict[str, list[str]] = {}
    by_split: dict[str, list[Sample]] = {s: [] for s in SPLITS}
    skipped: Counter[str] = Counter()
    seen: dict[str, str] = {}

    def err(kind: str, detail: str) -> None:
        errors.setdefault(kind, []).append(detail)

    for r in rows:
        split = r["split"]
        if split not in by_split:
            skipped[str(split)] += 1
            continue
        key = r["original_sha256"]
        path = r["path"]
        if not _HEX64.match(key or ""):
            err("bad_original_sha256", path)
            continue
        if not _HEX64.match(r["sha256"] or ""):
            err("bad_sha256", path)
            continue
        if key in seen:
            err("duplicate_key", f"{key[:16]}: {seen[key]} and {path}")
            continue
        seen[key] = path
        slug = r["species_slug"]
        if slug not in index_of:
            err("species_not_in_labels", f"{slug}: {path}")
            continue
        if r["class_index"] != index_of[slug]:
            err(
                "class_index_mismatch",
                f"{slug}: {r['class_index']} != {index_of[slug]}",
            )
            continue
        meta = {
            "class_index": index_of[slug],
            "license": {"raw": r["license"], "spdx": r["license_spdx"]},
            "observation_id": r["observation_id"] or "",
            "original_sha256": key,
            "set": r["set"],
            "sha256": r["sha256"],
            "species_slug": slug,
        }
        by_split[split].append(Sample(key, path, r["sha256"], index_of[slug], meta))
    return by_split, {"errors": errors, "skipped_rows_by_split": dict(skipped)}


def plan_order(samples: Sequence[Sample], seed: int, split: str) -> list[Sample]:
    """Sorted by key, then shuffled deterministically (explicit seed, per split)."""
    ordered = sorted(samples, key=lambda s: s.key)
    random.Random(f"{seed}:{split}").shuffle(ordered)
    return ordered


class _HashingWriter:
    """File-like sink that counts bytes and hashes them while writing to a real file."""

    def __init__(self, fileobj: Any) -> None:
        self._f = fileobj
        self._h = hashlib.sha256()
        self.count = 0

    def write(self, data: bytes) -> int:
        self._h.update(data)
        self.count += len(data)
        return self._f.write(data)

    def hexdigest(self) -> str:
        return self._h.hexdigest()


def _member(name: str, size: int) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size = size
    ti.mtime = 0
    ti.mode = 0o644
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    ti.type = tarfile.REGTYPE
    return ti


def _padded(n: int) -> int:
    return _BLOCK + math.ceil(n / _BLOCK) * _BLOCK


def sample_members(sample: Sample, jpg: bytes) -> list[tuple[str, bytes]]:
    """The three tar members of one sample, in the contract order (.cls, .jpg, .json)."""
    payload = {
        "cls": str(sample.class_index).encode("ascii"),
        "jpg": jpg,
        "json": (
            json.dumps(
                sample.meta, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            + "\n"
        ).encode("utf-8"),
    }
    return [(f"{sample.key}.{ext}", payload[ext]) for ext in MEMBER_ORDER]


class _ShardWriter:
    def __init__(
        self, split_dir: Path, split: str, target_bytes: int, n_classes: int
    ) -> None:
        self.split_dir = split_dir
        self.split = split
        self.target = target_bytes
        self.n_classes = n_classes
        self.shards: list[dict[str, Any]] = []
        self._tar: tarfile.TarFile | None = None
        self._raw: Any = None
        self._sink: _HashingWriter | None = None
        self._name = ""
        self._est = 0
        self._count = 0
        self._classes: list[int] = []
        split_dir.mkdir(parents=True, exist_ok=True)

    def _open(self) -> None:
        self._name = f"{self.split}-{len(self.shards):06d}.tar"
        self._raw = (self.split_dir / self._name).open("wb")
        self._sink = _HashingWriter(self._raw)
        self._tar = tarfile.open(  # noqa: SIM115 - closed in _close
            fileobj=self._sink, mode="w|", format=tarfile.USTAR_FORMAT
        )
        self._est = 0
        self._count = 0
        self._classes = [0] * self.n_classes

    def add(self, sample: Sample, jpg: bytes) -> None:
        if self._tar is None:
            self._open()
        assert self._tar is not None
        for name, data in sample_members(sample, jpg):
            self._tar.addfile(_member(name, len(data)), io.BytesIO(data))
            self._est += _padded(len(data))
        self._count += 1
        self._classes[sample.class_index] += 1
        if self._est >= self.target:
            self._close()

    def _close(self) -> None:
        if self._tar is None:
            return
        assert self._sink is not None
        self._tar.close()
        self._raw.close()
        self.shards.append(
            {
                "name": self._name,
                "split": self.split,
                "samples": self._count,
                "bytes": self._sink.count,
                "sha256": self._sink.hexdigest(),
                "class_counts": self._classes,
            }
        )
        self._tar = None
        self._raw = None
        self._sink = None

    def finish(self) -> list[dict[str, Any]]:
        self._close()
        return self.shards

    def abort(self) -> None:
        """Drop the partial shard (the staging directory is removed by the caller)."""
        if self._tar is not None:
            self._tar.close()  # finish the stream before closing the file
            self._raw.close()
            self._tar = None
            self._raw = None
            self._sink = None


def pack(
    splits_dir: Path,
    images_dir: Path,
    out_dir: Path,
    *,
    hf_repo: str,
    hf_revision: str,
    seed: int = DEFAULT_SEED,
    train_shard_bytes: int = TRAIN_SHARD_BYTES,
    eval_shard_bytes: int = EVAL_SHARD_BYTES,
    overwrite: bool = False,
) -> PackResult:
    check_output_dir(out_dir, overwrite=overwrite)
    manifest_path = splits_dir / "split_manifest.parquet"
    labels_path = splits_dir / "labels.json"
    for p in (manifest_path, labels_path):
        if not p.is_file():
            raise PackError(f"missing input: {p} (run prepare_data first)")
    report_path = splits_dir / "split_report.json"
    report: dict[str, Any] = {}
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "OK":
            raise PackError(
                f"{report_path}: prepare_data status is {report.get('status')!r}"
            )
        if report.get("hf_revision") not in (None, hf_revision):
            raise PackError(
                f"split_report was built from HF revision {report.get('hf_revision')}, "
                f"but pack_shards is configured for {hf_revision}"
            )

    labels = load_labels(labels_path)
    by_split, findings = load_samples(manifest_path, labels)
    errors: dict[str, list[str]] = dict(findings["errors"])
    if errors:
        return PackResult(False, errors=errors)

    staging = out_dir / ".staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    targets = {
        "train": train_shard_bytes,
        "val": eval_shard_bytes,
        "test": eval_shard_bytes,
    }
    all_shards: list[dict[str, Any]] = []
    totals: dict[str, Any] = {}
    try:
        for split in SPLITS:
            writer = _ShardWriter(staging / split, split, targets[split], len(labels))
            ordered = plan_order(by_split[split], seed, split)
            for s in ordered:
                src = images_dir / s.path
                try:
                    data = src.read_bytes()
                except OSError:
                    errors.setdefault("missing_image", []).append(s.path)
                    continue
                if hashlib.sha256(data).hexdigest() != s.sha256:
                    errors.setdefault("sha256_mismatch", []).append(s.path)
                    continue
                if not errors:
                    writer.add(s, data)
            if errors:
                writer.abort()
                shards: list[dict[str, Any]] = []
            else:
                shards = writer.finish()
            all_shards.extend(shards)
            counts = [0] * len(labels)
            for sh in shards:
                counts = [
                    a + b for a, b in zip(counts, sh["class_counts"], strict=True)
                ]
            totals[split] = {
                "shards": len(shards),
                "samples": sum(sh["samples"] for sh in shards),
                "bytes": sum(sh["bytes"] for sh in shards),
                "class_counts": counts,
            }
        if errors:
            return PackResult(False, errors=errors)
        index = _build_index(
            all_shards,
            totals,
            labels,
            manifest_path,
            labels_path,
            report,
            hf_repo=hf_repo,
            hf_revision=hf_revision,
            seed=seed,
            targets=targets,
            skipped=findings["skipped_rows_by_split"],
        )
        (staging / "shards.json").write_text(
            json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        sums = [f"{sh['sha256']}  {sh['split']}/{sh['name']}" for sh in all_shards]
        sums.append(f"{sha256_file(staging / 'shards.json')}  shards.json")
        (staging / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
        _publish(staging, out_dir)
        return PackResult(True, index=index)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _publish(staging: Path, out_dir: Path) -> None:
    """Move finished outputs from staging into place, replacing older ones."""
    for name in (*SPLITS, "shards.json", "SHA256SUMS"):
        dest = out_dir / name
        if dest.is_dir():
            shutil.rmtree(dest)
        elif dest.exists():
            dest.unlink()
        src = staging / name
        if src.exists():
            src.replace(dest)


def _build_index(
    shards: list[dict[str, Any]],
    totals: dict[str, Any],
    labels: Sequence[str],
    manifest_path: Path,
    labels_path: Path,
    report: dict[str, Any],
    *,
    hf_repo: str,
    hf_revision: str,
    seed: int,
    targets: dict[str, int],
    skipped: dict[str, int],
) -> dict[str, Any]:
    index: dict[str, Any] = {
        "pack_version": PACK_VERSION,
        "hf_repo": hf_repo,
        "hf_revision": hf_revision,
        "split_manifest_sha256": sha256_file(manifest_path),
        "labels_sha256": sha256_file(labels_path),
        "seed": seed,
        "shuffle": "sorted by original_sha256, then random.Random(f'{seed}:{split}').shuffle",
        "tar_format": "USTAR, mtime=0, uid=gid=0, mode=0644, members .cls .jpg .json",
        "target_shard_bytes": targets,
        "labels": list(labels),
        "rows_skipped_by_split": skipped,
        "totals": totals,
        "shards": shards,
    }
    if report.get("salt_fingerprint"):
        index["split_salt_fingerprint"] = report["salt_fingerprint"]
    return index


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m grzybobranie_ml.pack_shards", description=__doc__
    )
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "data.json"))
    ap.add_argument("--splits-dir", default=str(REPO_ROOT / "data" / "splits"))
    ap.add_argument(
        "--images-dir", help="local dataset copy (default: data/hf_raw/<revision>/)"
    )
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "shards"))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--train-shard-mib", type=float, default=TRAIN_SHARD_BYTES / 2**20)
    ap.add_argument("--eval-shard-mib", type=float, default=EVAL_SHARD_BYTES / 2**20)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    revision = cfg["hf_dataset_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        print(
            "hf_dataset_revision must be a full 40-character commit SHA",
            file=sys.stderr,
        )
        return 2
    images_dir = (
        Path(args.images_dir)
        if args.images_dir
        else REPO_ROOT / "data" / "hf_raw" / revision
    )
    if is_windows_mount(images_dir):
        print(
            f"warning: images dir {images_dir} is on a Windows drive (slow)",
            file=sys.stderr,
        )
    try:
        result = pack(
            Path(args.splits_dir),
            images_dir,
            Path(args.out),
            hf_repo=cfg["hf_dataset_repo"],
            hf_revision=revision,
            seed=args.seed,
            train_shard_bytes=int(args.train_shard_mib * 2**20),
            eval_shard_bytes=int(args.eval_shard_mib * 2**20),
            overwrite=args.overwrite,
        )
    except PackError as exc:
        print(f"pack_shards: {exc}", file=sys.stderr)
        return 2
    if not result.ok:
        print("pack_shards FAILED (nothing was published):", file=sys.stderr)
        for kind, items in sorted(result.errors.items()):
            print(f"  {kind}: {len(items)} (e.g. {items[:3]})", file=sys.stderr)
        return 2
    for split, t in result.index["totals"].items():
        print(
            f"{split}: {t['samples']} samples in {t['shards']} shards, {t['bytes']} bytes"
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
