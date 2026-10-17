"""Publish a trained steering model to the Hugging Face Hub, behind a quality gate.

Gate (only publish "if it works"): over the seeds, curated must beat random on held-out curve
MAE by more than one standard deviation of the random runs. Used by both the CLI
(``python src/main.py publish``) and the platform's ``publish_model`` task.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np


def gate(ab_rows: list[dict], arm: str = "curated", baseline: str = "random",
         key: str = "mae_curve_deg") -> dict:
    """``ab_rows`` = rows of steering_ab_<state>.csv (or the equivalent dicts)."""
    rows = {r["arm"]: r for r in ab_rows}
    if arm not in rows or baseline not in rows:
        return {"passed": False, "reason": f"need both {arm!r} and {baseline!r} results"}
    a, b = rows[arm], rows[baseline]
    gain = float(b[f"{key}_mean"]) - float(a[f"{key}_mean"])
    margin = float(b[f"{key}_std"])
    passed = gain > margin and int(a["seeds"]) >= 2
    return {"passed": passed, "arm": arm, "baseline": baseline, "metric": key,
            "arm_mean": float(a[f"{key}_mean"]), "baseline_mean": float(b[f"{key}_mean"]),
            "improvement": gain, "baseline_std": margin,
            "improvement_pct": 100 * gain / float(b[f"{key}_mean"]) if b[f"{key}_mean"] else None,
            "reason": "curated beats random by more than the random runs' std" if passed else
                      "improvement is within seed noise (or fewer than 2 seeds)"}


def model_card(repo: str, metrics: dict, *, gate_result: dict | None = None,
               ab_rows: list[dict] | None = None, datasheet: dict | None = None,
               recipe: dict | None = None) -> str:
    lines = [
        "---", "license: mit", "tags: [driving, steering, data-curation, kuration, comma2k19]",
        "datasets: [commaai/comma2k19]", "---", "",
        f"# {repo.split('/')[-1]}", "",
        "A steering-angle model (ResNet-18 on 3 stacked 160×120 frames + speed), trained on a "
        "**curated** subset of comma2k19 built with "
        "kuration-drive, a Kuration SDK plugin that drops recordings whose "
        "logged actions disagree with the observed ego-motion and stratifies rare manoeuvres.",
        "", "**It is a demonstration of data curation, not a driving model.**", "",
        "## Held-out results (clean test routes)", "",
    ]
    if ab_rows:
        lines += ["| training data | seeds | MAE all (°) | MAE curves (°) | MAE straights (°) |",
                  "|---|---|---|---|---|"]
        for r in ab_rows:
            lines.append(f"| {r['arm']} | {r['seeds']} | {float(r['mae_deg_mean']):.2f} ± "
                         f"{float(r['mae_deg_std']):.2f} | {float(r['mae_curve_deg_mean']):.2f} ± "
                         f"{float(r['mae_curve_deg_std']):.2f} | "
                         f"{float(r['mae_straight_deg_mean']):.2f} ± "
                         f"{float(r['mae_straight_deg_std']):.2f} |")
        lines.append("")
    lines += ["This checkpoint: " + ", ".join(
        f"{k} = {metrics[k]:.3f}" for k in ("mae_deg", "mae_curve_deg", "mae_straight_deg")
        if isinstance(metrics.get(k), (int, float))), ""]
    if gate_result:
        lines += ["## Publish gate", "", f"`{json.dumps(gate_result, default=str)}`", ""]
    if recipe:
        lines += ["## Dataset recipe", "", "```json", json.dumps(recipe, indent=1), "```", ""]
    if datasheet:
        lines += ["## Datasheet", "", "```json", json.dumps(datasheet, indent=1, default=str),
                  "```", ""]
    lines += ["## Inputs", "", "`config.json`: 3 consecutive RGB frames (120×160, uint8 scaled to "
              "[-1, 1]) stacked to 9 channels, plus speed / 30 m/s; output × 10 = steering-wheel "
              "angle in degrees.", "", "## Limits", "",
              "Highway commute data from one car (comma2k19 Chunk 1). Not for vehicle control."]
    return "\n".join(lines)


def publish_folder(model_dir: Path, repo: str, token: str, card: str, *,
                   private: bool = False, extra_files: dict[str, Path] | None = None) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo, private=private, exist_ok=True, repo_type="model")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for f in Path(model_dir).iterdir():
            if f.is_file() and f.suffix in {".safetensors", ".bin", ".json", ".md", ".parquet"}:
                shutil.copy2(f, stage / f.name)
        for name, path in (extra_files or {}).items():
            shutil.copy2(path, stage / name)
        (stage / "README.md").write_text(card)
        api.upload_folder(folder_path=str(stage), repo_id=repo, repo_type="model",
                          commit_message="kuration-drive sample model")
    return f"https://huggingface.co/{repo}"


def best_seed(results_dir: Path, arm: str, state: str) -> dict:
    runs = [json.loads(p.read_text()) for p in sorted((results_dir / "runs").glob(
        f"{arm}_{state}_s*.json"))]
    if not runs:
        raise SystemExit(f"no runs for {arm}/{state} in {results_dir}")
    return min(runs, key=lambda r: r["mae_curve_deg"] if np.isfinite(r["mae_curve_deg"])
               else r["mae_deg"])
