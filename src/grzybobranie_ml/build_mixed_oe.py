"""Build a leak-free mixed Outlier Exposure (OE) manifest.

Combines:
1. Filtered fungal OE rows from the 69 non-Top-100 reserve species manifest,
   removing every row overlapping val/test splits (on author_key, normalized author,
   observation_id, photo_id, original_sha256, sha256) and asserting zero overlap
   with in-distribution classes, ood-v1, duplicates, and forbidden licenses (ND/ARR).
2. All verified non-fungi CC0 rows from data/oe_cc0_v2/oe_manifest.csv.

Writes <out_dir>/oe_manifest.csv and <out_dir>/summary.json (gitignored under data/).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from grzybobranie_ml import oe as oe_mod
from grzybobranie_ml import train_data as td

MIXED_OE_COLUMNS = (
    "photo_id",
    "observation_id",
    "sha256",
    "original_sha256",
    "image_url",
    "source_url",
    "author",
    "author_key",
    "license",
    "license_url",
    "source",
    "category",
    "species_slug",
    "oe_source",
    "is_fungi",
    "image_root",
    "local_path",
)


def _norm_str(v: Any) -> str:
    return str(v or "").strip()


def _norm_author(v: Any) -> str:
    return _norm_str(v).lower()


def _collect_exclusions(
    split_rows: Iterable[Mapping[str, Any]],
    hf_rows: Iterable[Mapping[str, Any]] | None = None,
    in_dist_slugs: Iterable[str] = (),
) -> dict[str, set[str]]:
    """Collect strict leak-prevention exclusion sets from split_manifest + HF manifest."""
    val_test_paths: set[str] = set()
    ood_paths: set[str] = set()
    excl_author_keys: set[str] = set()
    excl_authors: set[str] = set()
    excl_obs: set[str] = set()
    excl_photo_ids: set[str] = set()
    excl_orig_sha: set[str] = set()
    excl_sha: set[str] = set()
    ood_species: set[str] = set()

    for r in split_rows:
        sp = _norm_str(r.get("split")).lower()
        p = _norm_str(r.get("path"))
        for col, target in (
            ("observation_id", excl_obs),
            ("photo_id", excl_photo_ids),
            ("original_sha256", excl_orig_sha),
            ("sha256", excl_sha),
        ):
            val = _norm_str(r.get(col))
            if val:
                target.add(val)
        if sp in ("val", "test", "ood"):
            ak = _norm_str(r.get("author_key"))
            if ak:
                excl_author_keys.add(ak)
            au = _norm_author(r.get("author"))
            if au:
                excl_authors.add(au)
            if sp in ("val", "test") and p:
                val_test_paths.add(p)
            elif sp == "ood":
                if p:
                    ood_paths.add(p)
                sl = _norm_str(r.get("species_slug"))
                if sl:
                    ood_species.add(sl)

    if hf_rows is not None:
        heldout_paths = val_test_paths | ood_paths
        for r in hf_rows:
            p = _norm_str(r.get("path"))
            if p not in heldout_paths:
                continue
            au = _norm_author(r.get("author"))
            if au:
                excl_authors.add(au)
            ak = _norm_str(r.get("author_key"))
            if ak:
                excl_author_keys.add(ak)
            pid = _norm_str(r.get("photo_id"))
            if pid:
                excl_photo_ids.add(pid)

    return {
        "author_keys": excl_author_keys,
        "authors": excl_authors,
        "observation_ids": excl_obs,
        "photo_ids": excl_photo_ids,
        "original_sha256s": excl_orig_sha,
        "sha256s": excl_sha,
        "forbidden_species": set(in_dist_slugs) | ood_species,
    }


def filter_fungal_oe_rows(
    fungal_rows: Sequence[Mapping[str, Any]],
    exclusions: Mapping[str, set[str]],
    *,
    fungal_root: Path | None = None,
    only_existing: bool = False,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Filter fungal OE rows against held-out splits, licenses, and duplicates."""
    dropped = Counter()
    kept: list[dict[str, str]] = []
    seen_orig_sha: set[str] = set()
    seen_sha: set[str] = set()
    seen_path: set[str] = set()
    per_species = Counter()
    licenses = Counter()
    existing_files = 0
    missing_files = 0
    missing_species: set[str] = set()

    root_str = str(fungal_root) if fungal_root is not None else ""

    for r in fungal_rows:
        slug = _norm_str(r.get("species_slug"))
        path = _norm_str(r.get("path") or r.get("local_path"))
        sha = _norm_str(r.get("sha256"))
        orig_sha = _norm_str(r.get("original_sha256"))
        obs_id = _norm_str(r.get("observation_id"))
        photo_id = _norm_str(r.get("photo_id"))
        ak = _norm_str(r.get("author_key"))
        au = _norm_author(r.get("author"))
        lic = _norm_str(r.get("license"))
        lic_url = _norm_str(r.get("license_url"))

        reasons: list[str] = []
        if slug in exclusions["forbidden_species"]:
            reasons.append("forbidden_species")
        if not oe_mod.is_allowed_oe_license(
            lic, lic_url, allow_hf_reserve_licenses=True
        ):
            reasons.append("forbidden_license")
        if orig_sha and orig_sha in exclusions["original_sha256s"]:
            reasons.append("overlap_original_sha256")
        if sha and sha in exclusions["sha256s"]:
            reasons.append("overlap_sha256")
        if obs_id and obs_id in exclusions["observation_ids"]:
            reasons.append("overlap_observation_id")
        if photo_id and photo_id in exclusions["photo_ids"]:
            reasons.append("overlap_photo_id")
        if ak and ak in exclusions["author_keys"]:
            reasons.append("overlap_author_key")
        if au and au in exclusions["authors"]:
            reasons.append("overlap_author_norm")
        if (
            (orig_sha and orig_sha in seen_orig_sha)
            or (sha and sha in seen_sha)
            or (path and path in seen_path)
        ):
            reasons.append("duplicate")

        if reasons:
            dropped["total_dropped"] += 1
            for reason in reasons:
                dropped[reason] += 1
            continue

        if fungal_root is not None:
            if (fungal_root / path).is_file():
                existing_files += 1
            else:
                missing_files += 1
                missing_species.add(slug)
                if only_existing:
                    dropped["total_dropped"] += 1
                    dropped["missing_local_file"] += 1
                    continue

        if orig_sha:
            seen_orig_sha.add(orig_sha)
        if sha:
            seen_sha.add(sha)
        if path:
            seen_path.add(path)
        per_species[slug] += 1
        licenses[lic] += 1
        kept.append(
            {
                "photo_id": photo_id,
                "observation_id": obs_id,
                "sha256": sha,
                "original_sha256": orig_sha,
                "image_url": _norm_str(r.get("image_url")),
                "source_url": _norm_str(r.get("source_url")),
                "author": _norm_str(r.get("author")),
                "author_key": ak,
                "license": lic,
                "license_url": lic_url,
                "source": _norm_str(r.get("source")),
                "category": slug,
                "species_slug": slug,
                "oe_source": "fungal_reserve_69",
                "is_fungi": "true",
                "image_root": root_str,
                "local_path": path,
            }
        )

    counts = list(per_species.values())
    stats: dict[str, Any] = {
        "input_rows": len(fungal_rows),
        "retained_rows": len(kept),
        "dropped": dict(sorted(dropped.items())),
        "species_count": len(per_species),
        "per_species_min": min(counts) if counts else 0,
        "per_species_median": float(statistics.median(counts)) if counts else 0.0,
        "per_species_max": max(counts) if counts else 0,
        "licenses": dict(sorted(licenses.items())),
        "local_files_existing": existing_files,
        "local_files_missing": missing_files,
        "local_missing_species_count": len(missing_species),
        "local_missing_species": sorted(missing_species),
    }
    return kept, stats


def build_mixed_oe(
    *,
    fungal_manifest: Path,
    fungal_root: Path,
    nonfungi_manifest: Path,
    nonfungi_root: Path,
    split_manifest: Path,
    hf_manifest: Path | None,
    labels_path: Path,
    out_dir: Path,
    only_existing: bool = False,
) -> dict[str, Any]:
    """Build <out_dir>/oe_manifest.csv and <out_dir>/summary.json."""
    import pyarrow.parquet as pq

    in_dist_slugs = td.load_labels(labels_path)

    split_cols = [
        "path",
        "split",
        "species_slug",
        "sha256",
        "original_sha256",
        "observation_id",
        "author_key",
    ]
    st = pq.read_table(split_manifest)
    split_rows = st.select([c for c in split_cols if c in st.schema.names]).to_pylist()

    hf_rows = None
    if hf_manifest is not None and hf_manifest.is_file():
        hf_cols = ["path", "author", "author_key", "photo_id"]
        ht = pq.read_table(hf_manifest)
        hf_rows = ht.select([c for c in hf_cols if c in ht.schema.names]).to_pylist()

    exclusions = _collect_exclusions(split_rows, hf_rows, in_dist_slugs=in_dist_slugs)

    with open(fungal_manifest, encoding="utf-8", newline="") as fh:
        fungal_raw = list(csv.DictReader(fh))

    fungal_kept, fungal_stats = filter_fungal_oe_rows(
        fungal_raw,
        exclusions,
        fungal_root=fungal_root.expanduser().resolve(),
        only_existing=only_existing,
    )

    nonfungi_raw = oe_mod.load_oe_manifest(nonfungi_manifest)
    nonfungi_kept: list[dict[str, str]] = []
    nonfungi_missing = 0
    nf_root_resolved = nonfungi_root.expanduser().resolve()
    seen_sha = {r["sha256"] for r in fungal_kept if r["sha256"]}
    for r in nonfungi_raw:
        if not oe_mod.is_cc0(r.get("license", ""), r.get("license_url")):
            raise ValueError(f"Non-CC0 row in nonfungi manifest: {r.get('photo_id')}")
        sha = _norm_str(r.get("sha256"))
        if sha and sha in seen_sha:
            raise ValueError(f"Duplicate sha256 between fungal and nonfungi OE: {sha}")
        if sha:
            seen_sha.add(sha)
        lp = _norm_str(r.get("local_path"))
        if not (nf_root_resolved / lp).is_file():
            nonfungi_missing += 1
        nonfungi_kept.append(
            {
                "photo_id": _norm_str(r.get("photo_id")),
                "observation_id": _norm_str(r.get("observation_id")),
                "sha256": sha,
                "original_sha256": _norm_str(r.get("original_sha256")),
                "image_url": _norm_str(r.get("image_url")),
                "source_url": _norm_str(r.get("source_url")),
                "author": _norm_str(r.get("author")),
                "author_key": _norm_str(r.get("author_key")),
                "license": _norm_str(r.get("license")),
                "license_url": _norm_str(r.get("license_url")),
                "source": _norm_str(r.get("source")),
                "category": _norm_str(r.get("category")),
                "species_slug": "",
                "oe_source": "nonfungi_cc0_v2",
                "is_fungi": "false",
                "image_root": str(nonfungi_root),
                "local_path": lp,
            }
        )

    combined = fungal_kept + nonfungi_kept
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "oe_manifest.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MIXED_OE_COLUMNS)
        writer.writeheader()
        writer.writerows(combined)

    summary = {
        "manifest_csv": str(out_csv),
        "only_existing": only_existing,
        "total_rows": len(combined),
        "fungal_reserve_69": fungal_stats,
        "nonfungi_cc0_v2": {
            "input_rows": len(nonfungi_raw),
            "retained_rows": len(nonfungi_kept),
            "local_files_missing": nonfungi_missing,
        },
        "exclusions_counts": {k: len(v) for k, v in sorted(exclusions.items())},
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m grzybobranie_ml.build_mixed_oe",
        description="Build leak-free mixed OE manifest (69 reserve fungi + oe_cc0_v2)",
    )
    ap.add_argument(
        "--fungal-manifest",
        type=Path,
        default=Path("data/oe_mushrooms_69_raw/oe_mushrooms_69_manifest.csv"),
    )
    ap.add_argument(
        "--fungal-root",
        type=Path,
        default=Path("~/hf-768/upload").expanduser(),
    )
    ap.add_argument(
        "--nonfungi-manifest",
        type=Path,
        default=Path("data/oe_cc0_v2/oe_manifest.csv"),
    )
    ap.add_argument(
        "--nonfungi-root",
        type=Path,
        default=Path("data/oe_cc0_v2"),
    )
    ap.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("data/splits/split_manifest.parquet"),
    )
    ap.add_argument(
        "--hf-manifest",
        type=Path,
        default=Path(
            "data/hf_raw/e14a78d9aa6b244bd193daaa7a29ac5ebefbdf61/manifest_768.parquet"
        ),
    )
    ap.add_argument("--labels", type=Path, default=Path("data/splits/labels.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/oe_mixed_v1"))
    ap.add_argument(
        "--only-existing",
        action="store_true",
        help="Keep only fungal rows whose image file already exists under --fungal-root",
    )
    args = ap.parse_args(argv)
    summary = build_mixed_oe(
        fungal_manifest=args.fungal_manifest,
        fungal_root=args.fungal_root,
        nonfungi_manifest=args.nonfungi_manifest,
        nonfungi_root=args.nonfungi_root,
        split_manifest=args.split_manifest,
        hf_manifest=args.hf_manifest,
        labels_path=args.labels,
        out_dir=args.out_dir,
        only_existing=args.only_existing,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

