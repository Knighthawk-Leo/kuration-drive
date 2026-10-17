"""Turn a run's tables into results/<run>/: CSVs, charts and summary.json (read by the web UI)."""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np

from .pipelines import ARMS
from .plotstyle import ARM_COLORS, CHART, MUTED, TEXT, apply


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def steering_ab(res_dir: Path, state: str) -> list[dict]:
    runs = [json.loads(Path(p).read_text())
            for p in sorted(glob.glob(str(res_dir / "runs" / f"*_{state}_s*.json")))]
    rows = []
    for arm in ARMS:
        rs = [r for r in runs if r["arm"] == arm]
        if not rs:
            continue
        row = {"arm": arm, "seeds": len(rs)}
        for k in ("mae_deg", "mae_curve_deg", "mae_straight_deg"):
            v = np.array([r[k] for r in rs], dtype=float)
            row[f"{k}_mean"] = float(np.mean(v))
            row[f"{k}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        rows.append(row)
    if rows:
        with (res_dir / f"steering_ab_{state}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def _bar(ax, labels, values, colors, errs=None, fmt="{:.1f}"):
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, yerr=errs, capsize=4,
                  error_kw={"ecolor": TEXT, "elinewidth": 1})
    ax.set_xticks(x, labels)
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, color=TEXT, xytext=(0, 2),
                    textcoords="offset points")


def charts(res_dir: Path, state: str, det, comp, ab) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply()
    made = []
    if det:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        labels = [d["group"].split(" (")[0] for d in det]
        cols = [CHART["grey"] if d["group"].startswith("clean") else CHART["green"] for d in det]
        _bar(ax, labels, [100 * d["rate"] for d in det], cols, fmt="{:.0f}%")
        ax.set_ylabel("% segments flagged INCONSISTENT")
        ax.set_title(f"Fault detection ({state}): grey = false alarms, green = recall")
        ax.tick_params(axis="x", labelrotation=20)
        fig.tight_layout()
        fig.savefig(res_dir / f"fault_detection_{state}.png", dpi=150)
        plt.close(fig)
        made.append(f"fault_detection_{state}.png")
    if comp:
        keys = [("faulty_pct", "faulty"), ("curve_pct", "curve"), ("lane_pct", "lane change"),
                ("brake_pct", "hard brake")]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        width = 0.8 / len(comp)
        x = np.arange(len(keys))
        for i, c in enumerate(comp):
            ax.bar(x + i * width - 0.4 + width / 2, [c[k] for k, _ in keys], width,
                   label=c["arm"], color=ARM_COLORS.get(c["arm"], MUTED))
        ax.set_xticks(x, [lbl for _, lbl in keys])
        ax.set_ylabel("% of selected windows")
        ax.set_title("What each arm is made of (same size, same pool)")
        ax.legend(fontsize=8, ncols=len(comp), loc="upper center", bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        fig.savefig(res_dir / f"arm_composition_{state}.png", dpi=150)
        plt.close(fig)
        made.append(f"arm_composition_{state}.png")
    if ab:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=False)
        for ax, (k, title) in zip(axes, (("mae_deg", "all test windows"),
                                         ("mae_curve_deg", "curves only"))):
            _bar(ax, [r["arm"] for r in ab], [r[f"{k}_mean"] for r in ab],
                 [ARM_COLORS[r["arm"]] for r in ab], errs=[r[f"{k}_std"] for r in ab],
                 fmt="{:.2f}")
            ax.set_title(f"Steering MAE, {title}")
            ax.set_ylabel("degrees (mean ± std over seeds)")
            ax.tick_params(axis="x", labelrotation=15)
        fig.tight_layout()
        fig.savefig(res_dir / f"steering_ab_{state}.png", dpi=150)
        plt.close(fig)
        made.append(f"steering_ab_{state}.png")
    return made


def run(run_dir: Path, state: str, results_root: str = "results") -> dict:
    res_dir = Path(results_root) / run_dir.name
    res_dir.mkdir(parents=True, exist_ok=True)
    det = _read_csv(res_dir / f"fault_detection_{state}.csv")
    comp = _read_csv(res_dir / f"arm_composition_{state}.csv")
    ab = steering_ab(res_dir, state)
    meta = json.loads((run_dir / "meta.json").read_text())
    th_path = run_dir / f"thresholds_{state}.json"
    calib_path = run_dir / "flow_calib.json"

    faults = [d for d in det if not d["group"].startswith("clean")]
    summary = {
        "run": run_dir.name, "state": state, "video": meta["video"],
        "segments": len(meta["segments"]),
        "routes": len({m["route"] for m in meta["segments"]}),
        "thresholds": json.loads(th_path.read_text()) if th_path.exists() else None,
        "flow_calibration": json.loads(calib_path.read_text()) if calib_path.exists() else None,
        "fault_detection": det,
        "recall_all_faults": (sum(d["flagged"] for d in faults) /
                              max(1, sum(d["segments"] for d in faults))) if faults else None,
        "recall_conclusive": (sum(d["flagged"] for d in faults) /
                              max(1, sum(d["segments"] - d["inconclusive"] for d in faults)))
        if faults else None,
        "false_alarm_test": next((d["rate"] for d in det if d["group"].startswith("clean_test")),
                                 None),
        "arm_composition": comp, "steering_ab": ab,
        "charts": charts(res_dir, state, det, comp, ab),
    }
    (res_dir / f"summary_{state}.json").write_text(json.dumps(summary, indent=1))
    print(f"[evaluate] {res_dir}/summary_{state}.json; charts: {summary['charts']}")
    return summary
