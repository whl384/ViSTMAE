"""Evaluate the contextual decoder on the clean SWaT split with matched training."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import run_branch_ablation as branch
from run_swat_clean import fingerprint, load_matrix, paths_for
from run_swat_decoder_ablation import read_metric_rows, score_unmasked, train_model
from run_swat_masked_decoder import ContextualTemporalMAE, save_events
from utils.config import SIGNAL_PHYSICAL_CONFIGS
from utils.profiler import DataCharacteristicProfiler


DATASET = "SWaT"
ARMS = {
    "legacy_full_kl": ("legacy", "full"),
    "contextual_full_kl": ("contextual", "full"),
    "contextual_no_kl": ("contextual", "no_adversarial"),
}
METRICS = ("VUS_ROC", "VUS_PR", "standard_Best_F1")
CONTRASTS = (
    ("decoder_given_kl", "contextual_full_kl", "legacy_full_kl"),
    ("kl_given_decoder", "contextual_full_kl", "contextual_no_kl"),
)


def load_clean_data(paths):
    train, _ = load_matrix(paths[0])
    test, _ = load_matrix(paths[1])
    if train.shape[1] != test.shape[1] or np.array_equal(train, test):
        raise ValueError("SWaT requires independent train and test matrices with the same sensors")
    labels = np.load(paths[2], allow_pickle=False).reshape(-1)
    if len(labels) != len(test) or len(test) < branch.WINDOW_SIZE:
        raise ValueError("Invalid SWaT labels or test length")
    fit = train[:int(0.8 * len(train))]
    mean = fit.mean(axis=0, dtype=np.float64)
    std = fit.std(axis=0, dtype=np.float64)
    active = std > 1e-4
    channels = int(active.sum())
    usable = len(fit) // branch.WINDOW_SIZE * branch.WINDOW_SIZE
    if channels < 3 or usable < 4 * branch.WINDOW_SIZE:
        raise ValueError("Not enough active sensors or training windows")
    fit = fit[:, active]
    normalized = ((fit - mean[active]) / std[active]).astype(np.float32)
    windows = torch.from_numpy(
        normalized[:usable].reshape(-1, branch.WINDOW_SIZE, channels).transpose(0, 2, 1).copy(),
    )
    test = ((test[:, active] - mean[active]) / std[active]).astype(np.float32)
    return fit, test, labels, windows, channels


def atomic_json(path, values):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def make_model(channels, device, seed, architecture):
    branch.seed_everything(seed)
    model = branch.build_model(channels, device, None)
    shared_init = branch.initialization_digest(model)
    if architecture == "contextual":
        with torch.random.fork_rng(devices=[]):
            model.temporal_mae = ContextualTemporalMAE(model.temporal_mae).to(device)
    return model, shared_init, branch.initialization_digest(model)


def evaluate_arm(name, args, windows, test, labels, weights, cfg, cache, channels, device,
                 expected_shared, expected_contextual):
    architecture, recipe = ARMS[name]
    model, shared_init, full_init = make_model(channels, device, args.seed, architecture)
    if expected_shared is not None and shared_init != expected_shared:
        raise ValueError("The shared model initialization differs across experiment arms")
    if architecture == "contextual" and expected_contextual is not None and full_init != expected_contextual:
        raise ValueError("The contextual decoder initialization differs across experiment arms")
    report = args.output_dir / f"{name}.json"
    archive = args.output_dir / f"{name}_scores.npz"
    checkpoint = args.output_dir / f"{name}.pt"
    if args.resume and all(path.is_file() for path in (report, archive, checkpoint)):
        recorded = json.loads(report.read_text(encoding="utf-8"))
        if recorded["shared_initial_state"] != shared_init or recorded["initial_state"] != full_init:
            raise ValueError(f"{name}: saved initialization differs")
        with np.load(archive, allow_pickle=False) as data:
            if not np.array_equal(data["labels"], labels):
                raise ValueError(f"{name}: saved test labels differ")
            score = data["score"]
        print(f"  reused completed {name}", flush=True)
        return recorded["metrics"], score, shared_init, full_init
    if recipe == "no_adversarial":
        model.dino_to_ts.requires_grad_(False)
    if checkpoint.is_file():
        branch.restore_trained_weights(model, checkpoint, full_init)
        print(f"  restored {checkpoint.name}", flush=True)
    else:
        train_model(model, windows, channels, device, cfg, args, recipe, cache)
        branch.save_trained_weights(model, checkpoint, full_init)
        print(f"  saved {checkpoint.name}", flush=True)
    streams = score_unmasked(model, test, device, args, cfg, recipe, cache)
    score = branch.score_legacy_variant(streams, weights, cfg, smooth=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    metrics = read_metric_rows({name: score}, labels)[0]
    np.savez_compressed(archive, score=score, labels=labels)
    atomic_json(report, {
        "metrics": metrics, "shared_initial_state": shared_init, "initial_state": full_init,
        "architecture": architecture, "recipe": recipe,
        "positive_kl": 0.10 if recipe == "full" else 0.0,
        "negative_kl": 0.10 if recipe == "full" else 0.0,
    })
    return metrics, score, shared_init, full_init


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--feature-batch-size", type=int, default=4)
    parser.add_argument("--score-batch-size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.feature_batch_size, args.score_batch_size) < 1:
        parser.error("Epochs and batch sizes must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    paths = paths_for(args.data_root)
    config = {
        "dataset": DATASET, "data_sha256": {path.name: fingerprint(path) for path in paths},
        "train_prefix_fraction": 0.8,
        "epochs": args.epochs, "seed": args.seed, "device": str(device), "torch_version": str(torch.__version__),
        "feature_batch_size": args.feature_batch_size, "score_batch_size": args.score_batch_size,
        "source_sha256": {filename: fingerprint(Path(__file__).with_name(filename)) for filename in
                          ("run_swat_decoder_pair.py", "run_swat_masked_decoder.py", "run_swat_decoder_ablation.py",
                           "run_swat_clean.py", "run_branch_ablation.py")},
        "arms": {name: list(choices) for name, choices in ARMS.items()},
    }
    root = args.output_dir
    config_path = root / "config.json"
    if args.resume:
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
            parser.error("Resume requires the same data, code, and settings")
    else:
        root.mkdir(parents=True, exist_ok=False)
        atomic_json(config_path, config)
    train, test, labels, windows, channels = load_clean_data(paths)
    cfg = SIGNAL_PHYSICAL_CONFIGS[DATASET].copy()
    weights = tuple(map(float, DataCharacteristicProfiler().profile_and_route(train)["convex_weights"]))
    coverage = (len(test) - branch.WINDOW_SIZE) // branch.STRIDE * branch.STRIDE + branch.WINDOW_SIZE
    test, labels = test[:coverage], (labels[:coverage] > 0).astype(np.int32)
    if np.unique(labels).size != 2:
        raise ValueError("Expected two test classes")
    cache, rows, scores = {}, {}, {}
    shared, contextual = None, None

    for name, (architecture, _) in ARMS.items():
        print(f"{DATASET} seed {args.seed}: {name}", flush=True)
        row, score, shared, initialization = evaluate_arm(
            name, args, windows, test, labels, weights, cfg, cache, channels, device, shared, contextual,
        )
        if architecture == "contextual":
            contextual = initialization
        rows[name], scores[name] = row, score
        branch.write_csv(root / "metrics.csv", list(rows.values()), list(row))
    comparisons = []
    for title, enabled, reference in CONTRASTS:
        differences = {key: rows[enabled][key] - rows[reference][key] for key in METRICS}
        comparisons.append({"contrast": title, "enabled": enabled, "reference": reference, **differences})
    branch.write_csv(root / "paired_deltas.csv", comparisons, list(comparisons[0]))
    save_events(root, labels, scores)
    print(f"Saved results in {root.resolve()}", flush=True)


if __name__ == "__main__":
    main()
