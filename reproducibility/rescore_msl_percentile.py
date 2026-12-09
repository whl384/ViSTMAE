"""Re-score the saved MSL test sequence with percentile fusion."""
import argparse
import json
from pathlib import Path

import numpy as np

from utils.postprocess import apply_post_processing, calibrate_score
from vus.metrics import get_metrics
from vus.metrics_helper import calc_standard_f1


def branch_percentile(raw, config, rectify=False):
    score = calibrate_score(raw, center_weight=config["center_weight"])
    ratio = config["rectify_ratio"]
    if rectify:
        score = ratio * np.maximum(0.0, score) + (1.0 - ratio) * score
    quantile = config["baseline_quantile"]
    baseline = np.percentile(score, quantile) if quantile > 0 else np.min(score)
    score = np.log1p(np.maximum(0.0, score - (1.0 - ratio) * baseline) + 1e-5)
    score = apply_post_processing(score, config)

    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    midranks = np.cumsum(counts) - (counts + 1) / 2
    return midranks[inverse] / len(score)


def summarize(score, labels):
    vus = get_metrics(score, labels, metric="vus", slidingWindow=224)
    return {
        "VUS_ROC": float(vus["VUS_ROC"]),
        "standard_best_f1": float(calc_standard_f1(score, labels, steps=600)[2]),
        "VUS_PR": float(vus["VUS_PR"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="Saved both_off.npz.")
    parser.add_argument("--temporal-bias", type=float, default=0.02)
    parser.add_argument("--min-penalty", type=float, default=0.025)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite([args.temporal_bias, args.min_penalty]).all():
        parser.error("Fusion coefficients must be finite.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    metadata_path = args.scores.with_suffix(".json")
    config = json.loads(metadata_path.read_text(encoding="utf-8"))["scoring_config"]
    with np.load(args.scores, allow_pickle=False) as saved:
        labels = saved["labels"]
        raw_visual = saved["raw_visual"]
        raw_temporal = saved["raw_temporal"]
        original = saved["legacy_fusion"]

    if len(labels) != 73728 or not all(
        x.shape == labels.shape and np.isfinite(x).all()
        for x in (raw_visual, raw_temporal, original)
    ):
        parser.error("Expected aligned scores for all 73,728 MSL test points in this protocol.")

    visual = branch_percentile(raw_visual, config)
    temporal = branch_percentile(raw_temporal, config, rectify=True)
    fused = np.maximum(visual, temporal + args.temporal_bias)
    fused -= args.min_penalty * np.minimum(visual, temporal)
    report = {
        "source": str(args.scores),
        "n_points": len(labels),
        "temporal_bias": args.temporal_bias,
        "min_penalty": args.min_penalty,
        "original_fusion": summarize(original, labels),
        "percentile_fusion": summarize(fused, labels),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
