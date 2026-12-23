"""Outlier Exposure (OE) and the asymmetric toxic->edible loss, both opt-in.

Ported 20.12.2026 from the Antigravity branch `feat/p0-p6-ml-pipeline` (train.py,
curate_oe.py) and adapted to the shard pipeline on `main`:

* :class:`EnergyBoundedOELoss` - Liu et al. (2020) energy-bounded OE margin loss with a
  smooth (quadratic, then linear) hinge.
* :class:`SafetyCrossEntropyLoss` - weighted, label-smoothed CE plus an extra penalty
  `-log(1 - p_danger)` on the edible look-alikes of a toxic target. Edible targets get
  no extra penalty. With `safety_lambda = 0` it equals `nn.CrossEntropyLoss`.
* :func:`load_oe_manifest` / :func:`check_oe_manifest` - read an external OE manifest
  (e.g. `data/oe_cc0_v2/oe_manifest.csv`) and verify it is strictly CC0, outside
  `data/ood-v1/` and disjoint from the split manifest (train/val/test/ood) and the pinned
  HF manifest on sha256, original_sha256, observation_id, photo_id and URLs.
* :class:`OEImageDataset` - map-style dataset over the OE images; per-sample randomness
  comes from `random.Random(f"{seed}:oe:{epoch}:{idx}")`, so it never touches the global
  RNG state used by the classifier stream.

Nothing here is used unless the training config has `oe.enabled = true` or
`safety_loss.enabled = true`. CLI: `python -m grzybobranie_ml.oe check --manifest ...`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import Dataset

TOXIC = {"trujący", "śmiertelny"}
EDIBLE = {"jadalny"}
CC0_LICENSES = {"cc0", "cc0-1.0", "cc0_1.0", "cc-zero", "public-domain-zero"}
HF_RESERVE_ALLOWED_LICENSES = CC0_LICENSES | {
    "cc-by",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by-2.0",
    "cc-by-sa",
    "cc-by-sa-4.0",
    "cc-by-sa-3.0",
    "cc-by-nc",
    "cc-by-nc-4.0",
    "cc-by-nc-3.0",
    "pd-self",
    "pd",
}
ID_COLUMNS = ("photo_id", "observation_id")
HASH_COLUMNS = ("sha256", "original_sha256")
URL_COLUMNS = ("image_url", "source_url")


# --------------------------------------------------------------------------- losses


class EnergyBoundedOELoss(nn.Module):
    """Liu et al. (2020): push E(in) below `margin_in` and E(OE) above `margin_out`.

    `E(x) = -T * logsumexp(z / T)`; lower energy = more in-distribution.
    """

    def __init__(
        self,
        margin_in: float = -7.0,
        margin_out: float = -3.0,
        temperature: float = 1.0,
        beta: float = 2.0,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        if margin_in >= margin_out:
            raise ValueError("margin_in must be strictly less than margin_out")
        if beta <= 0.0:
            raise ValueError("beta must be > 0")
        self.margin_in = float(margin_in)
        self.margin_out = float(margin_out)
        self.temperature = float(temperature)
        self.beta = float(beta)

    def energy(self, logits: torch.Tensor) -> torch.Tensor:
        t = self.temperature
        return -t * torch.logsumexp(logits.float() / t, dim=-1)

    def _hinge(self, violation: torch.Tensor) -> torch.Tensor:
        pos = F.relu(violation)
        b = self.beta
        return torch.where(pos <= b, 0.5 * pos.pow(2), b * (pos - 0.5 * b))

    def forward(self, in_logits: torch.Tensor, oe_logits: torch.Tensor) -> torch.Tensor:
        loss_in = self._hinge(self.energy(in_logits) - self.margin_in).mean()
        loss_out = self._hinge(self.margin_out - self.energy(oe_logits)).mean()
        return loss_in + loss_out


def toxic_edible_from_pairs_json(
    path: str | Path,
) -> tuple[set[str], set[str], list[tuple[str, str]]]:
    """(toxic slugs, edible slugs, dangerous pairs) from configs/karty_sobowtory.json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    toxic, edible = set(), set()
    for card in data.get("karty", []):
        status = str(card.get("status_jadalnosci", "")).strip().lower()
        if status in TOXIC:
            toxic.add(card["slug"])
        elif status in EDIBLE:
            edible.add(card["slug"])
    pairs = [tuple(p["klasy"]) for p in data.get("proponowane_DANGEROUS_PAIRS", [])]
    pairs += [tuple(p["para"]) for p in data.get("dodatkowe_pary_do_rozważenia", [])]
    return toxic, edible, [(a, b) for a, b in pairs]


def danger_mask(
    labels: Sequence[str],
    toxic: set[str],
    edible: set[str],
    pairs: Iterable[tuple[str, str]],
    general_weight: float = 0.25,
) -> torch.Tensor:
    """K x K weights: row = true toxic class, column = edible prediction to penalise.

    Dangerous look-alike pairs get weight 1.0; any other toxic->edible cell gets
    `general_weight` (0 disables it). Rows of edible / unknown classes stay 0.
    """
    if general_weight < 0:
        raise ValueError("general_weight must be >= 0")
    idx = {s: i for i, s in enumerate(labels)}
    m = torch.zeros((len(labels), len(labels)), dtype=torch.float32)
    if general_weight > 0:
        for t in toxic & idx.keys():
            for e in edible & idx.keys():
                m[idx[t], idx[e]] = float(general_weight)
    for a, b in pairs:
        if a not in idx or b not in idx:
            continue
        if a in toxic and b in edible:
            m[idx[a], idx[b]] = 1.0
        if b in toxic and a in edible:
            m[idx[b], idx[a]] = 1.0
    return m


class SafetyCrossEntropyLoss(nn.Module):
    """CE (class weights, label smoothing) + `safety_lambda * mean(-log(1 - p_danger))`."""

    def __init__(
        self,
        mask: torch.Tensor,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.1,
        safety_lambda: float = 0.5,
    ) -> None:
        super().__init__()
        if safety_lambda < 0:
            raise ValueError("safety_lambda must be >= 0")
        self.label_smoothing = float(label_smoothing)
        self.safety_lambda = float(safety_lambda)
        self.register_buffer("mask", mask.float())
        self.register_buffer(
            "class_weights",
            class_weights.float() if class_weights is not None else None,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z = logits.float()
        ce = F.cross_entropy(
            z, targets, weight=self.class_weights, label_smoothing=self.label_smoothing
        )
        if self.safety_lambda <= 0:
            return ce
        p_danger = (F.softmax(z, dim=-1) * self.mask[targets]).sum(-1)
        penalty = -torch.log1p(-p_danger.clamp(0.0, 1.0 - 1e-6))
        return ce + self.safety_lambda * penalty.mean()


# --------------------------------------------------------------------------- OE manifest


def is_cc0(license_name: str, license_url: str | None = None) -> bool:
    lic = (license_name or "").strip().lower().replace(" ", "-")
    if lic in CC0_LICENSES:
        return True
    url = (license_url or "").lower()
    return "publicdomain/zero" in url and lic in ("", "cc0")


def is_allowed_oe_license(
    license_name: str,
    license_url: str | None = None,
    *,
    allow_hf_reserve_licenses: bool = False,
) -> bool:
    """Validate an OE image license.

    Strictly CC0-only by default. When allow_hf_reserve_licenses=True (for the
    verified 69-species HF reserve manifest), allows CC0, CC BY, CC BY-SA, CC BY-NC,
    and pd-self, while still rejecting any ND / ARR / unknown license.
    """
    if not allow_hf_reserve_licenses:
        return is_cc0(license_name, license_url)
    lic = (license_name or "").strip().lower().replace(" ", "-").replace("_", "-")
    if not lic:
        return is_cc0(license_name, license_url)
    if "nd" in lic.split("-") or "arr" in lic or "all-rights-reserved" in lic:
        return False
    if lic in HF_RESERVE_ALLOWED_LICENSES:
        return True
    return is_cc0(license_name, license_url)


def resolve_oe_image_path(
    row: Mapping[str, str],
    default_images_dir: str | Path,
    root_map: Mapping[str, str | Path] | None = None,
) -> Path:
    """Resolve an OE row's image path across single-root or multi-root manifests."""
    local_path = str(row["local_path"])
    oe_src = str(row.get("oe_source") or "").strip()
    if root_map and oe_src and oe_src in root_map:
        return Path(root_map[oe_src]).expanduser() / local_path
    img_root = str(row.get("image_root") or "").strip()
    if img_root:
        return Path(img_root).expanduser() / local_path
    return Path(default_images_dir) / local_path


def _is_fungi_row(row: Mapping[str, Any]) -> bool:
    return str(row.get("is_fungi") or "").strip().lower() in ("true", "1", "yes")


def compute_oe_sample_weights(
    rows: Sequence[Mapping[str, Any]],
    *,
    fungal_fraction: float = 0.75,
    balance_fungal_species: bool = True,
) -> list[float]:
    """Per-sample weights for WeightedRandomSampler over a mixed fungal + non-fungal OE pool.

    If all rows are non-fungal (or all fungal), returns uniform weights (or species-balanced
    weights for all-fungal). For a mixed pool, total fungal probability mass equals
    fungal_fraction and non-fungal mass equals (1 - fungal_fraction).
    """
    if not 0.0 <= fungal_fraction <= 1.0:
        raise ValueError("fungal_fraction must be in [0, 1]")
    if not rows:
        return []
    fungi_flags = [_is_fungi_row(r) for r in rows]
    n_fungi = sum(fungi_flags)
    n_non = len(rows) - n_fungi
    if n_fungi == 0:
        return [1.0 / len(rows)] * len(rows)
    if n_non == 0:
        fungal_fraction = 1.0

    sp_counts: dict[str, int] = {}
    if balance_fungal_species:
        for r, is_f in zip(rows, fungi_flags, strict=True):
            if is_f:
                sp = str(r.get("species_slug") or r.get("category") or "").strip()
                sp_counts[sp] = sp_counts.get(sp, 0) + 1
    n_species = max(1, len(sp_counts))

    weights: list[float] = []
    for r, is_f in zip(rows, fungi_flags, strict=True):
        if is_f:
            if balance_fungal_species:
                sp = str(r.get("species_slug") or r.get("category") or "").strip()
                weights.append(fungal_fraction / (n_species * sp_counts[sp]))
            else:
                weights.append(fungal_fraction / n_fungi)
        else:
            weights.append((1.0 - fungal_fraction) / n_non)
    return weights


def canonical_url(url: str) -> str:
    """Scheme/host lower-case, no query or fragment, no trailing slash."""
    u = (url or "").strip()
    if not u:
        return ""
    p = urlsplit(u)
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/"), "", ""))


def load_oe_manifest(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"OE manifest {path} is empty")
    if "local_path" not in rows[0]:
        raise ValueError(f"OE manifest {path} has no local_path column")
    return rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _keys(rows: Iterable[Mapping[str, Any]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {
        c: set()
        for c in (
            *ID_COLUMNS,
            *HASH_COLUMNS,
            *URL_COLUMNS,
            "heldout_author_key",
            "heldout_author",
        )
    }
    for r in rows:
        for c in (*ID_COLUMNS, *HASH_COLUMNS):
            v = str(r.get(c) or "").strip()
            if v:
                out[c].add(v)
        for c in URL_COLUMNS:
            v = canonical_url(str(r.get(c) or ""))
            if v:
                out[c].add(v)
        sp = str(r.get("split") or "").strip().lower()
        if sp in ("val", "test", "ood"):
            ak = str(r.get("author_key") or "").strip()
            if ak:
                out["heldout_author_key"].add(ak)
            au = str(r.get("author") or "").strip().lower()
            if au:
                out["heldout_author"].add(au)
    return out


def check_oe_manifest(
    manifest: str | Path,
    images_dir: str | Path,
    reference_rows: Iterable[Mapping[str, Any]],
    *,
    verify_files: bool = True,
    allow_hf_reserve_licenses: bool = False,
    root_map: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Validate an OE manifest. Returns a report; report['ok'] is False on any problem.

    reference_rows: every row the OE set must not overlap (split manifest incl. ood,
    plus optionally the pinned HF manifest). Checked columns: photo_id, observation_id,
    sha256, original_sha256, canonical image/source URLs, and val/test/ood author keys.
    """
    manifest = Path(manifest).resolve()
    images_dir = Path(images_dir).resolve()
    problems: list[dict[str, Any]] = []
    if "ood-v1" in manifest.parts or "ood-v1" in images_dir.parts:
        problems.append({"problem": "oe_inside_ood_v1", "path": str(manifest)})
    rows = load_oe_manifest(manifest)
    ref = _keys(reference_rows)
    seen_sha: set[str] = set()
    overlaps: dict[str, int] = {}
    missing = bad_sha = bad_lic = dup = 0
    for r in rows:
        if not is_allowed_oe_license(
            r.get("license", ""),
            r.get("license_url"),
            allow_hf_reserve_licenses=allow_hf_reserve_licenses,
        ):
            bad_lic += 1
            if bad_lic <= 5:
                problems.append(
                    {
                        "problem": "not_cc0"
                        if not allow_hf_reserve_licenses
                        else "forbidden_license",
                        "photo_id": r.get("photo_id"),
                        "license": r.get("license"),
                    }
                )
        for c in (*ID_COLUMNS, *HASH_COLUMNS):
            v = str(r.get(c) or "").strip()
            if v and v in ref[c]:
                overlaps[c] = overlaps.get(c, 0) + 1
        for c in URL_COLUMNS:
            v = canonical_url(str(r.get(c) or ""))
            if v and v in ref[c]:
                overlaps[c] = overlaps.get(c, 0) + 1
        ak = str(r.get("author_key") or "").strip()
        if ak and ak in ref["heldout_author_key"]:
            overlaps["heldout_author_key"] = overlaps.get("heldout_author_key", 0) + 1
        au = str(r.get("author") or "").strip().lower()
        if au and au in ref["heldout_author"]:
            overlaps["heldout_author"] = overlaps.get("heldout_author", 0) + 1
        sha = str(r.get("sha256") or "")
        if sha in seen_sha:
            dup += 1
        seen_sha.add(sha)
        if verify_files:
            p = resolve_oe_image_path(r, images_dir, root_map=root_map)
            if not p.is_file():
                missing += 1
            elif sha and _sha256_file(p) != sha:
                bad_sha += 1
    for c, n in sorted(overlaps.items()):
        problems.append({"problem": "overlap_with_dataset", "column": c, "rows": n})
    if bad_lic:
        problems.append(
            {
                "problem": "not_cc0_total"
                if not allow_hf_reserve_licenses
                else "forbidden_license_total",
                "rows": bad_lic,
            }
        )
    if missing:
        problems.append({"problem": "image_missing", "rows": missing})
    if bad_sha:
        problems.append({"problem": "image_sha256_mismatch", "rows": bad_sha})
    if dup:
        problems.append({"problem": "duplicate_sha256", "rows": dup})
    cats: dict[str, int] = {}
    for r in rows:
        cats[r.get("category", "")] = cats.get(r.get("category", ""), 0) + 1
    return {
        "ok": not problems,
        "manifest": str(manifest),
        "manifest_sha256": _sha256_file(manifest),
        "rows": len(rows),
        "categories": dict(sorted(cats.items())),
        "files_verified": verify_files,
        "allow_hf_reserve_licenses": allow_hf_reserve_licenses,
        "problems": problems,
    }


class OEImageDataset(Dataset):
    """OE images from a manifest; returns transformed tensors only (no labels)."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, str]],
        images_dir: str | Path,
        transform: Any,
        seed: int = 0,
        *,
        root_map: Mapping[str, str | Path] | None = None,
    ) -> None:
        self.paths = [
            resolve_oe_image_path(r, images_dir, root_map=root_map) for r in rows
        ]
        missing = [p for p in self.paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} OE images missing, e.g. {missing[0]}"
            )
        self.transform = transform
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            img = (ImageOps.exif_transpose(im) or im).convert("RGB")
        return self.transform(img, random.Random(f"{self.seed}:oe:{self.epoch}:{idx}"))


# --------------------------------------------------------------------------- CLI


def _reference_rows(
    split_manifest: Path, hf_manifest: Path | None
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    cols = [*ID_COLUMNS, *HASH_COLUMNS, *URL_COLUMNS, "split", "author_key", "author"]
    rows: list[dict[str, Any]] = []
    for p in (split_manifest, hf_manifest):
        if p is None:
            continue
        t = pq.read_table(p)
        rows += t.select([c for c in cols if c in t.schema.names]).to_pylist()
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m grzybobranie_ml.oe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="verify an OE manifest (CC0, disjointness, files)")
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument(
        "--images-dir", type=Path, default=None, help="default: manifest folder"
    )
    c.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("data/splits/split_manifest.parquet"),
    )
    c.add_argument(
        "--hf-manifest", type=Path, default=None, help="pinned manifest_768.parquet"
    )
    c.add_argument("--no-verify-files", action="store_true")
    c.add_argument(
        "--allow-hf-reserve-licenses",
        action="store_true",
        help="allow CC0/CC BY/CC BY-SA/CC BY-NC/pd-self (0 ND/ARR) for HF reserve OE",
    )
    c.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    args = ap.parse_args(argv)
    rep = check_oe_manifest(
        args.manifest,
        args.images_dir or args.manifest.parent,
        _reference_rows(args.split_manifest, args.hf_manifest),
        verify_files=not args.no_verify_files,
        allow_hf_reserve_licenses=args.allow_hf_reserve_licenses,
    )
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
