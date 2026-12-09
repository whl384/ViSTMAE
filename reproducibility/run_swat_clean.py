"""Audit SWaT and evaluate train-only physical residual scoring."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from utils.config import SIGNAL_PHYSICAL_CONFIGS
from utils.postprocess import apply_post_processing
from vus.utils.metrics import metricor


WINDOW, STRIDE = 224, 16
LAGS = (1, 8, 32)
ALPHA = 0.01
SCORE_KEYS = ("level", "spatial", "temporal")

def standard_best_f1(score, labels):
    """Same 600 candidate thresholds as ViST-MAE, with counts from one sort."""
    order = np.argsort(score)
    sorted_score = score[order]
    true_count = np.r_[0, np.cumsum(labels[order], dtype=np.int64)]
    cuts = np.r_[np.quantile(score, np.linspace(0.8, 0.999, 300)),
                 np.linspace(score.min(), score.max(), 300)]
    start = np.searchsorted(sorted_score, cuts, side="left")
    return float(np.max(2.0 * (true_count[-1] - true_count[start]) /
                        (true_count[-1] + len(score) - start)))


def range_vus(score, labels, window, samples=250):
    """Use the original VUS thresholds and range extensions, accumulating by score rank."""
    grader = metricor()
    events = grader.range_convers_new(labels)
    thresholds = np.sort(score)[len(score) - 1 - np.linspace(0, len(score) - 1, samples).astype(int)]
    ascending = thresholds[::-1]
    bins = np.searchsorted(ascending, score, side="right")
    support = grader.new_sequence(labels, events, window)
    indices = np.concatenate([np.arange(left, right + 1) for left, right in support])
    support_bins = bins[indices]
    actual = labels[indices]
    positives = int(labels.sum())

    def by_threshold(rank, weights=None):
        hist = np.bincount(rank, weights=weights, minlength=samples + 1)
        return np.cumsum(hist[:0:-1])

    count = by_threshold(bins)
    rocs, prs = [], []
    for width in range(window + 1):
        extended = grader.sequencing(labels, events, width)
        ranges = grader.new_sequence(extended, events, width)
        hits = [bins[left:right + 1].max() for left, right in ranges]
        exists = by_threshold(np.asarray(hits, dtype=np.int64)) / len(ranges)
        weights = extended[indices]
        tp = by_threshold(support_bins, weights)
        extra_positive = by_threshold(support_bins, weights * (1 - actual))
        adjusted_positive = positives + extra_positive / 2.0
        tpr = np.minimum(tp / adjusted_positive, 1.0) * exists
        fpr = (count - tp) / (len(labels) - adjusted_positive)
        precision = tp / count
        tpr, fpr = np.r_[0, tpr, 1], np.r_[0, fpr, 1]
        rocs.append(np.dot(np.diff(fpr), (tpr[1:] + tpr[:-1]) / 2))
        prs.append(np.dot(np.diff(tpr[:-1]), precision))
    return float(np.mean(rocs)), float(np.mean(prs))


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def paths_for(root):
    filenames = [f"SWaT_{suffix}.npy" for suffix in ("train", "test", "test_label")]
    for path in (root / "SWaT", root):
        paths = [path / name for name in filenames]
        if all(file.is_file() for file in paths):
            return paths
    raise FileNotFoundError(f"Missing SWaT NPY files under {root}")


def load_matrix(path):
    # This export stores scalar objects in a 2D array, not a list of sequences.
    original = np.load(path, allow_pickle=True)
    if original.ndim != 2:
        raise ValueError(f"{path}: expected a matrix of sensor readings")
    data = np.asarray(original, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: non-finite sensor readings")
    return data, str(original.dtype)


def temporal_design(values, stops):
    return np.concatenate([values[np.maximum(stops - lag, 0)] for lag in LAGS], axis=1)


def fit_auxiliary(train):
    mean = train.mean(axis=0, dtype=np.float64)
    scale = np.maximum(train.std(axis=0, dtype=np.float64), 1e-4)
    z = ((train - mean) / scale).astype(np.float32)
    covariance = np.cov(z, rowvar=False)
    precision = np.linalg.solve(covariance + ALPHA * np.eye(z.shape[1]), np.eye(z.shape[1]))
    leave_one_out = (precision / np.diag(precision)).astype(np.float32)

    indices = np.arange(max(LAGS), len(z), 4)
    inputs = temporal_design(z, indices).astype(np.float64)
    targets = z[indices].astype(np.float64)
    gram = inputs.T @ inputs / len(inputs)
    weights = np.linalg.solve(gram + ALPHA * np.eye(inputs.shape[1]),
                              inputs.T @ targets / len(inputs)).astype(np.float32)
    return mean, scale, leave_one_out, weights


def raw_auxiliary(values, model):
    mean, scale, leave_one_out, temporal_weights = model
    z = ((values - mean) / scale).astype(np.float32)
    level = np.abs(z)
    spatial = np.abs(z @ leave_one_out)
    temporal = np.empty_like(z)
    for start in range(0, len(z), 16_384):
        stop = min(start + 16_384, len(z))
        history = temporal_design(z, np.arange(start, stop))
        temporal[start:stop] = np.abs(z[start:stop] - history @ temporal_weights)
    return level, spatial, temporal


def calibrate_auxiliary(reference, observed):
    scaled = {}
    for name, calibration, values in zip(SCORE_KEYS, reference, observed):
        # Normal-only 99.5th percentile per sensor, with a numerical floor.
        high = np.maximum(np.quantile(calibration[max(LAGS):], 0.995, axis=0), 0.05)
        scaled[name] = np.max(np.log1p(values / high), axis=1)
    return scaled


def smooth_scores(values):
    return apply_post_processing(values, SIGNAL_PHYSICAL_CONFIGS["SWaT"])


def score_fusion(streams, weights, norms):
    fused = sum(weight * np.log1p(values / norm)
                for values, weight, norm in zip(streams, weights, norms) if weight > 0)
    return smooth_scores(fused)


def vistmae_experiment(train, calibration, test, auxiliary_cal, auxiliary_test, args, output):
    import torch

    import run_branch_ablation as branch
    from utils.profiler import DataCharacteristicProfiler

    dev = torch.device(args.device)
    mean = train.mean(axis=0, dtype=np.float64)
    scale = train.std(axis=0, dtype=np.float64)
    active = scale > 1e-4
    scale = scale[active]
    if active.sum() < 3:
        raise ValueError("Need at least three nonconstant training channels")

    def normalize(values):
        return ((values[:, active] - mean[active]) / scale).astype(np.float32)

    fit = normalize(train)
    size = len(fit) // WINDOW * WINDOW
    channels = fit.shape[1]
    windows = torch.from_numpy(fit[:size].reshape(-1, WINDOW, channels).transpose(0, 2, 1).copy())
    cfg = SIGNAL_PHYSICAL_CONFIGS["SWaT"].copy()
    branch.seed_everything(args.seed)
    model = branch.build_model(channels, dev, None)
    checkpoint = output / "vistmae.pt"
    init = branch.initialization_digest(model)
    if checkpoint.is_file():
        branch.restore_trained_weights(model, checkpoint, init)
    else:
        branch.train_model(model, windows, channels, dev, cfg, args, "full", {})
        branch.save_trained_weights(model, checkpoint, init)

    cal = branch.score_streams(model, normalize(calibration), channels, dev, cfg, args, "full", {})
    result = branch.score_streams(model, normalize(test), channels, dev, cfg, args, "full", {})
    profiler = DataCharacteristicProfiler().profile_and_route(train[:, active])
    weights = np.asarray(profiler["convex_weights"], dtype=float)
    legacy_result = result
    cal, result = np.maximum(cal, 0), np.maximum(result, 0)
    norms = np.maximum(np.quantile(cal, 0.995, axis=1), 1e-4)
    base = sum(weight * np.log1p(values / norm) for values, weight, norm in zip(result, weights, norms))
    cal_base = sum(weight * np.log1p(values / norm) for values, weight, norm in zip(cal, weights, norms))
    base_norm = max(float(np.quantile(cal_base, 0.995)), 1e-4)
    base_score = score_fusion((base,), (1.0,), (base_norm,))
    variants = {
        "vistmae_legacy_fusion": branch.score_legacy_variant(legacy_result, weights, cfg, smooth=True),
        "vistmae_normal_calibrated": base_score,
    }
    for name, reference in auxiliary_cal.items():
        aux_norm = max(float(np.quantile(reference, 0.995)), 1e-4)
        variants[f"vistmae_plus_{name}"] = score_fusion(
            (base, auxiliary_test[name]), (0.75, 0.25), (base_norm, aux_norm))
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--with-vistmae", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-batch-size", type=int, default=4)
    parser.add_argument("--score-batch-size", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.feature_batch_size, args.score_batch_size) < 1:
        parser.error("Epochs and batch sizes must be positive")
    sources = paths_for(args.data_root)
    train, train_dtype = load_matrix(sources[0])
    test, test_dtype = load_matrix(sources[1])
    if train.shape[1] != test.shape[1]:
        raise ValueError("SWaT channel count differs across train and test")
    if np.array_equal(train, test):
        raise ValueError("SWaT training and test data are identical")
    split = int(0.8 * len(train))
    if split < 4 * WINDOW or len(train) - split < WINDOW or len(test) < WINDOW:
        raise ValueError("SWaT arrays are too short")
    coverage = WINDOW + ((len(test) - WINDOW) // STRIDE) * STRIDE
    protocol = {
        "data_sha256": {file.name: fingerprint(file) for file in sources},
        "raw_train_dtype": train_dtype, "raw_test_dtype": test_dtype,
        "n_train": len(train), "n_fit": split, "n_calibration": len(train) - split,
        "n_test_raw": len(test), "n_scored": coverage,
        "sensor_count": train.shape[1], "lags": LAGS, "ridge": ALPHA,
        "with_vistmae": args.with_vistmae, "seed": args.seed, "epochs": args.epochs,
        "device": args.device, "feature_batch_size": args.feature_batch_size,
        "score_batch_size": args.score_batch_size,
    }
    audit = args.output_dir / "audit.json"
    if args.resume:
        if not audit.is_file() or json.loads(audit.read_text(encoding="utf-8")) != json.loads(json.dumps(protocol)):
            parser.error("--resume requires the same data and command settings")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        audit.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    fit, calibration, test = train[:split], train[split:], test[:coverage]
    print(f"fit={len(fit)} calibration={len(calibration)} test={len(test)}", flush=True)
    model = fit_auxiliary(fit)
    reference = raw_auxiliary(calibration, model)
    auxiliary_cal = calibrate_auxiliary(reference, reference)
    auxiliary_test = calibrate_auxiliary(reference, raw_auxiliary(test, model))
    scores = {name: smooth_scores(values) for name, values in auxiliary_test.items()}
    combined_cal = np.maximum.reduce(list(auxiliary_cal.values()))
    combined_test = np.maximum.reduce(list(auxiliary_test.values()))
    scores["physical_residual_fusion"] = smooth_scores(combined_test)
    if args.with_vistmae:
        references = {"physical_residuals": combined_cal, "temporal_residual": auxiliary_cal["temporal"]}
        targets = {"physical_residuals": combined_test, "temporal_residual": auxiliary_test["temporal"]}
        scores.update(vistmae_experiment(fit, calibration, test, references, targets,
                                        args, args.output_dir))

    # Labels are opened after every score vector has been fixed.
    labels = (np.load(sources[2], allow_pickle=False).reshape(-1) > 0).astype(np.int32)
    if len(labels) != protocol["n_test_raw"]:
        raise ValueError("Label count differs from the raw SWaT test length")
    labels = labels[:coverage]
    if np.unique(labels).size != 2:
        raise ValueError("SWaT metrics require normal and anomalous points")
    rows = []
    for name, values in scores.items():
        if len(values) != len(labels) or not np.isfinite(values).all():
            raise ValueError(f"Invalid scores for {name}")
        best = standard_best_f1(values, labels)
        roc, pr = range_vus(values, labels, WINDOW)
        rows.append({"method": name, "VUS_ROC": roc, "VUS_PR": pr, "standard_Best_F1": best})
        print(f"{name}: VUS-ROC={roc:.5f} | VUS-PR={pr:.5f} | Best-F1={best:.5f}", flush=True)
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.output_dir / "scores.npz", labels=labels, **scores)


if __name__ == "__main__":
    main()
