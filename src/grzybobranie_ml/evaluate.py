"""Evaluate a training run: metrics, temperature calibration, energy, high_stakes.

Usage::

    python -m grzybobranie_ml.evaluate --run runs/<run_id>                   # val only
    python -m grzybobranie_ml.evaluate --run runs/<run_id> --splits val,test # final report

``test`` is evaluated only when named explicitly (checkpoint and T are always
chosen on ``val``). Writes ``runs/<run_id>/eval/``: ``metrics.json``,
``report.md``, ``calibration.json`` (schema v1 ``calibration`` object, measured
on the float model), ``high_stakes_report.{json,md}`` and ``logits_<split>.npz``
(logits, labels, keys and observation ids; no images).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grzybobranie_ml import class_merge as cm
from grzybobranie_ml import train as tr
from grzybobranie_ml import train_data as td
from grzybobranie_ml import train_metrics as tm

TOXIC = {"trujący", "śmiertelny"}
EDIBLE = {"jadalny"}
PLANNED_HIGH_STAKES_RECALL_MIN = (
    0.85  # AGENTS.md planned target; release gate value still TBD
)
PLANNED_PAIR_CONFUSION_MAX = 0.05


def load_high_stakes(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return sorted(
            r["class"]
            for r in csv.DictReader(fh)
            if r.get("high_stakes", "").strip().lower() == "true"
        )


def load_pairs(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    status = {c["slug"]: c.get("status_jadalnosci", "") for c in data.get("karty", [])}
    pairs = [
        {"pair": p["klasy"], "group": p.get("grupa", "")}
        for p in data.get("proponowane_DANGEROUS_PAIRS", [])
    ]
    pairs += [
        {"pair": p["para"], "group": "dodatkowe"}
        for p in data.get("dodatkowe_pary_do_rozważenia", [])
    ]
    return pairs, status


def high_stakes_report(
    split: str,
    logits: np.ndarray,
    labels: np.ndarray,
    obs: Sequence[str],
    keys: Sequence[str],
    class_names: list[str],
    hs: list[str],
    pairs: list[dict[str, Any]],
    status: dict[str, str],
) -> dict[str, Any]:
    idx = {c: i for i, c in enumerate(class_names)}
    preds = logits.argmax(1)
    per = []
    for c in hs:
        if c not in idx:
            per.append({"class": c, "in_head": False})
            continue
        sel = labels == idx[c]
        n = int(sel.sum())
        ob = {o or f"key:{k}" for o, k, s in zip(obs, keys, sel, strict=True) if s}
        per.append(
            {
                "class": c,
                "in_head": True,
                "n_images": n,
                "n_observations": len(ob),
                "recall": float((preds[sel] == idx[c]).mean()) if n else None,
                "status_jadalnosci": status.get(c),
            }
        )
    recalls = [p["recall"] for p in per if p.get("recall") is not None]
    pair_rows = []
    for p in pairs:
        a, b = p["pair"]
        if a not in idx or b not in idx:
            pair_rows.append({"pair": [a, b], "group": p["group"], "in_head": False})
            continue
        row = {"pair": [a, b], "group": p["group"], "in_head": True}
        for src, dst in ((a, b), (b, a)):
            sel = labels == idx[src]
            n = int(sel.sum())
            rate = float((preds[sel] == idx[dst]).mean()) if n else None
            row[f"{src}->{dst}"] = {"n": n, "rate": rate}
        row["toxic_to_edible"] = [
            f"{s}->{d}"
            for s, d in ((a, b), (b, a))
            if status.get(s) in TOXIC and status.get(d) in EDIBLE
        ]
        rates = [
            row[f"{s}->{d}"]["rate"]
            for s, d in ((a, b), (b, a))
            if row[f"{s}->{d}"]["rate"] is not None
        ]
        row["max_rate"] = max(rates) if rates else None
        pair_rows.append(row)
    tox_edible = [
        {"from": s, "to": d, "rate": r[f"{s}->{d}"]["rate"], "n": r[f"{s}->{d}"]["n"]}
        for r in pair_rows
        if r.get("in_head")
        for s, d in (x.split("->") for x in r["toxic_to_edible"])
    ]
    # Any toxic (trujący/śmiertelny) image predicted as an edible class, over all classes.
    toxic_ids = [idx[c] for c, s in status.items() if s in TOXIC and c in idx]
    edible_ids = {idx[c] for c, s in status.items() if s in EDIBLE and c in idx}
    tsel = np.isin(labels, toxic_ids)
    any_tox_edible = (
        float(np.isin(preds[tsel], list(edible_ids)).mean()) if tsel.any() else None
    )
    return {
        "split": split,
        "variant": "top1_raw_logits",
        "variant_ood_accepted": "TBD (energy gate not calibrated yet, P5)",
        "high_stakes_classes": per,
        "macro_recall": float(np.mean(recalls)) if recalls else None,
        "min_recall": min(recalls) if recalls else None,
        "pairs": pair_rows,
        "toxic_to_edible_pairs": tox_edible,
        "toxic_predicted_as_any_edible_rate": any_tox_edible,
        "gate": {
            "threshold": "TBD (Wojciech, after the first baseline)",
            "planned_targets_agents_md": {
                "highStakesRecallMin": PLANNED_HIGH_STAKES_RECALL_MIN,
                "perPairConfusionMax": PLANNED_PAIR_CONFUSION_MAX,
            },
            "status": "closed (no threshold value yet)",
        },
        "note": "pairs and edibility statuses from configs/karty_sobowtory.json (status: proposal, not yet approved)",
    }


def _fmt(v: Any, nd: int = 3) -> str:
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _hs_markdown(reports: dict[str, dict[str, Any]]) -> str:
    lines = ["# Raport high_stakes (top-1, surowe logity)", ""]
    lines.append(
        "Próg bramki wydania: **TBD** (bramka zamknięta). Planowane cele z AGENTS.md: recall ≥ 0,85, pomyłka pary ≤ 0,05."
    )
    lines.append(
        "Pary i statusy jadalności: `configs/karty_sobowtory.json` (propozycja, niezatwierdzona)."
    )
    for split, r in reports.items():
        lines += [
            "",
            f"## {split}",
            "",
            (
                f"macro recall: **{_fmt(r['macro_recall'])}**, min recall: {_fmt(r['min_recall'])}, "
                f"trujący→dowolny jadalny: {_fmt(r['toxic_predicted_as_any_edible_rate'], 4)}"
            ),
            "",
        ]
        lines += [
            "| klasa | status | zdjęcia | obserwacje | recall |",
            "|---|---|---|---|---|",
        ]
        for p in sorted(
            r["high_stakes_classes"],
            key=lambda p: (p.get("recall") is None, p.get("recall") or 0),
        ):
            lines.append(
                f"| {p['class']} | {p.get('status_jadalnosci') or '–'} | {p.get('n_images', '–')} | "
                f"{p.get('n_observations', '–')} | {_fmt(p.get('recall'))} |"
            )
        worst = sorted(
            (
                x
                for x in r["pairs"]
                if x.get("in_head") and x.get("max_rate") is not None
            ),
            key=lambda x: -x["max_rate"],
        )[:15]
        lines += [
            "",
            "Pary sobowtórów (najgorsze 15 wg max odsetka pomyłki):",
            "",
            "| A | B | A→B | B→A | trujący→jadalny |",
            "|---|---|---|---|---|",
        ]
        for x in worst:
            a, b = x["pair"]
            lines.append(
                f"| {a} | {b} | {_fmt(x[f'{a}->{b}']['rate'])} (n={x[f'{a}->{b}']['n']}) | "
                f"{_fmt(x[f'{b}->{a}']['rate'])} (n={x[f'{b}->{a}']['n']}) | {', '.join(x['toxic_to_edible']) or '–'} |"
            )
    return "\n".join(lines) + "\n"


def top_confusions(
    cm: list[list[int]], names: list[str], n: int = 20
) -> list[dict[str, Any]]:
    a = np.asarray(cm)
    support = a.sum(1)
    out = []
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if i != j and a[i, j]:
                out.append(
                    {
                        "true": names[i],
                        "pred": names[j],
                        "count": int(a[i, j]),
                        "rate": float(a[i, j] / support[i]),
                    }
                )
    return sorted(out, key=lambda d: (-d["count"], d["true"], d["pred"]))[:n]


def evaluate_run(
    run_dir: Path,
    splits: Sequence[str],
    *,
    checkpoint: str = "best",
    exact_p1: bool = False,
    device: torch.device | None = None,
    num_workers: int | None = None,
    coverage_csv: Path = Path("configs/pokrycie-67.csv"),
    pairs_json: Path = Path("configs/karty_sobowtory.json"),
    val_subset_manifest: Path | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    subset_keys: set[str] | None = None
    if val_subset_manifest is not None:
        # Restrict val to the val rows of an earlier split manifest (e.g. bf2b19c4,
        # 13,082 images) so runs on a grown val stay comparable. Test is never touched.
        import pyarrow.parquet as pq

        t = pq.read_table(val_subset_manifest, columns=["original_sha256", "split"])
        subset_keys = {
            k
            for k, sp in zip(
                t["original_sha256"].to_pylist(), t["split"].to_pylist(), strict=True
            )
            if sp == "val"
        }
    if "val" not in splits:
        raise ValueError("val is required (temperature is fitted on val)")
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ck = torch.load(
        run_dir / "checkpoints" / f"{checkpoint}.pt",
        map_location="cpu",
        weights_only=False,
    )
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    merge_spec = cfg["data"].get("class_merge")
    shards = td.load_shard_index(
        Path(cfg["data"]["shards_dir"]),
        Path(cfg["data"]["labels"]),
        expected_num_classes=None if merge_spec else int(cfg["data"]["num_classes"]),
    )
    merge_plan = cm.build_class_merge(shards.labels, merge_spec)
    names = list(merge_plan.merged_labels) if merge_plan else list(shards.labels)
    label_map = merge_plan.index_map if merge_plan else None
    mcfg = dict(cfg["model"], pretrained=False)
    model, norm = tr.build_model(mcfg, len(names))
    state = (
        ck["model"]
        if checkpoint == "best"
        else (ck["ema"] if ck.get("ema") else ck["model"])
    )
    model.load_state_dict(state)
    model.to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    amp_dtype = tr._amp_dtype(cfg["train"]["amp"], device)
    tf = td.EvalTransform(
        size=int(cfg["data"]["image_size"]),
        mean=norm["mean"],
        std=norm["std"],
        exact_p1=exact_p1,
    )
    workers = int(
        num_workers if num_workers is not None else cfg["data"]["num_workers"]
    )
    out_dir = run_dir / "eval"
    if subset_keys is not None:
        out_dir = out_dir / "val_subset"
    out_dir.mkdir(parents=True, exist_ok=True)

    preds: dict[str, dict[str, Any]] = {}
    timing = {}
    for split in splits:
        t0 = time.time()
        loader = tr.make_loader(
            td.ShardStream(shards.shards[split], tf, shuffle=False, label_map=label_map),
            int(cfg["train"]["batch_size"]) * 2,
            workers,
            drop_last=False,
        )
        preds[split] = tr.predict(model, loader, device, amp_dtype)
        timing[split] = time.time() - t0
        if split == "val" and subset_keys is not None:
            pr = preds[split]
            keep = np.asarray([k in subset_keys for k in pr["keys"]], dtype=bool)
            found = {k for k in pr["keys"] if k in subset_keys}
            if len(found) != len(subset_keys):
                raise ValueError(
                    f"val subset: {len(subset_keys) - len(found)} of {len(subset_keys)} "
                    "reference val images are not in the current val split"
                )
            preds[split] = {
                "logits": pr["logits"][keep],
                "labels": pr["labels"][keep],
                "keys": [k for k, m_ in zip(pr["keys"], keep, strict=True) if m_],
                "obs": [o for o, m_ in zip(pr["obs"], keep, strict=True) if m_],
            }
        p = preds[split]
        np.savez_compressed(
            out_dir / f"logits_{split}.npz",
            logits=p["logits"],
            labels=p["labels"],
            keys=np.asarray(p["keys"]),
            obs=np.asarray(p["obs"]),
        )

    k = len(names)
    t = tm.fit_temperature(preds["val"]["logits"], preds["val"]["labels"])
    bins = int(cfg.get("eval", {}).get("ece_bins", 15))
    hs = load_high_stakes(coverage_csv)
    pairs, status = load_pairs(pairs_json)
    if merge_plan is not None:
        hs = merge_plan.remap_high_stakes(hs)
        pairs, status = merge_plan.remap_eval_pairs(pairs, status)
    metrics: dict[str, Any] = {
        "run": run_dir.name,
        "checkpoint": checkpoint,
        "checkpoint_epoch": ck.get("epoch"),
        "checkpoint_variant": ck.get("variant"),
        "preprocessing": "p1_exact" if exact_p1 else "p1_fast_pillow_box",
        "labels": names,
        "temperature": t,
        "splits": {},
    }
    if subset_keys is not None:
        metrics["val_subset"] = {
            "manifest": str(val_subset_manifest),
            "reference_val_images": len(subset_keys),
            "temperature_fit": "on the subset",
        }
    hs_reports = {}
    for split, p in preds.items():
        lg, lb = p["logits"], p["labels"]
        m = tm.classification_metrics(lg, lb, k)
        m["seconds"] = timing[split]
        m["nll"] = {"T1": tm.nll(lg, lb, 1.0), "T": tm.nll(lg, lb, t)}
        m["ece"] = {"T1": tm.ece(lg, lb, 1.0, bins), "T": tm.ece(lg, lb, t, bins)}
        m["energy"] = {
            "T1": tm.energy_stats(lg, lb, 1.0),
            "T": tm.energy_stats(lg, lb, t),
        }
        m["top_confusions"] = top_confusions(m["confusion"], names)
        metrics["splits"][split] = m
        hs_reports[split] = high_stakes_report(
            split, lg, lb, p["obs"], p["keys"], names, hs, pairs, status
        )

    cal: dict[str, Any] = {
        "calibrated": True,
        "method": "temperature",
        "temperature": round(t, 6),
        "fitSplit": "val",
        "eceBins": bins,
        "eceVal": round(metrics["splits"]["val"]["ece"]["T"]["ece"], 6),
        "measuredOn": "float",
    }
    if "test" in preds:
        lg, lb = preds["test"]["logits"], preds["test"]["labels"]
        cal["eceTest"] = round(metrics["splits"]["test"]["ece"]["T"]["ece"], 6)
        cal["eceTestCi95"] = [round(v, 6) for v in tm.ece_bootstrap_ci(lg, lb, t, bins)]
        cal["nTest"] = len(lb)
    metrics["calibration"] = cal
    (out_dir / "calibration.json").write_text(
        json.dumps(cal, indent=2), encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "high_stakes_report.json").write_text(
        json.dumps(hs_reports, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "high_stakes_report.md").write_text(
        _hs_markdown(hs_reports), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        _report_md(metrics, hs_reports, hs), encoding="utf-8"
    )
    return metrics


def _report_md(
    metrics: dict[str, Any], hs_reports: dict[str, Any], hs: list[str]
) -> str:
    names = metrics["labels"]
    L = [
        f"# Ewaluacja: {metrics['run']}",
        "",
        (
            f"Checkpoint: `{metrics['checkpoint']}` (epoka {metrics['checkpoint_epoch']}, "
            f"wariant {metrics['checkpoint_variant']}), preprocessing: {metrics['preprocessing']}. "
            f"T (dopasowane na val, NLL): **{metrics['temperature']:.4f}**."
        ),
        "",
        "| split | n | top-1 | top-5 | macro F1 | macro recall | NLL T=1 → T | ECE T=1 → T |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s, m in metrics["splits"].items():
        L.append(
            f"| {s} | {m['n']} | {m['top1']:.4f} | {m['top5']:.4f} | {m['macro_f1']:.4f} | {m['macro_recall']:.4f} | "
            f"{m['nll']['T1']:.4f} → {m['nll']['T']:.4f} | {m['ece']['T1']['ece']:.4f} → {m['ece']['T']['ece']:.4f} |"
        )
    L += [
        "",
        "## Energia E = −T·logsumexp(z/T) przy dopasowanym T (pod bramkę OOD, P5)",
        "",
        "| split | grupa | n | średnia | p5 | p50 | p95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for s, m in metrics["splits"].items():
        for g in ("correct", "incorrect"):
            e = m["energy"]["T"][g]
            if e.get("n"):
                L.append(
                    f"| {s} | {g} | {e['n']} | {e['mean']:.3f} | {e['p5']:.3f} | {e['p50']:.3f} | {e['p95']:.3f} |"
                )
    L += [
        "",
        "## Recall per klasa",
        "",
        "| klasa | high_stakes | "
        + " | ".join(f"{s} n | {s} recall" for s in metrics["splits"])
        + " |",
        "|---|---|" + "---|---|" * len(metrics["splits"]),
    ]
    for i, c in enumerate(names):
        cells = []
        for m in metrics["splits"].values():
            cells += [
                str(m["per_class"]["support"][i]),
                f"{m['per_class']['recall'][i]:.3f}",
            ]
        L.append(f"| {c} | {'tak' if c in hs else ''} | " + " | ".join(cells) + " |")
    for s, m in metrics["splits"].items():
        L += [
            "",
            f"## Najczęstsze pomyłki ({s})",
            "",
            "| prawdziwa | przewidziana | liczba | odsetek |",
            "|---|---|---|---|",
        ]
        L += [
            f"| {d['true']} | {d['pred']} | {d['count']} | {d['rate']:.3f} |"
            for d in m["top_confusions"]
        ]
    L += ["", "## high_stakes", ""]
    for s, r in hs_reports.items():
        L.append(
            f"- {s}: macro recall {_fmt(r['macro_recall'])}, min {_fmt(r['min_recall'])}, "
            f"trujący→dowolny jadalny {_fmt(r['toxic_predicted_as_any_edible_rate'], 4)}"
        )
    L.append(
        "\nSzczegóły: `high_stakes_report.md`. Próg bramki: TBD (bramka zamknięta)."
    )
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m grzybobranie_ml.evaluate")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument(
        "--splits", default="val", help="comma list; test only when named explicitly"
    )
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument(
        "--exact-p1",
        action="store_true",
        help="reference float64 P1 preprocessing (slower)",
    )
    ap.add_argument(
        "--val-subset-manifest",
        type=Path,
        default=None,
        help=(
            "split manifest whose val rows define a val subset (e.g. the bf2b19c4 "
            "manifest, 13,082 images); writes to <run>/eval/val_subset/"
        ),
    )
    ap.add_argument("--device", default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    args = ap.parse_args(argv)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    bad = [s for s in splits if s not in td.SPLITS]
    if bad:
        ap.error(f"unknown splits {bad}")
    m = evaluate_run(
        args.run,
        splits,
        checkpoint=args.checkpoint,
        exact_p1=args.exact_p1,
        device=torch.device(args.device) if args.device else None,
        num_workers=args.num_workers,
        val_subset_manifest=args.val_subset_manifest,
    )
    for s, x in m["splits"].items():
        print(
            f"[evaluate] {s}: n={x['n']} top1={x['top1']:.4f} top5={x['top5']:.4f} macro_f1={x['macro_f1']:.4f}"
        )
    print(f"[evaluate] T={m['temperature']:.4f} -> {args.run / 'eval'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
