"""Run ViST-MAE decoders under frozen per-dataset presets."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

for project in (Path(__file__).resolve().parent.parent, Path.cwd()):
    if (project / "models" / "ultimate_net.py").is_file() and (project / "utils" / "config.py").is_file():
        sys.path.insert(1, str(project))
        break

import numpy as np
import torch

import run_branch_ablation as branch
import run_dataset_kl_config as kl_training
import run_kl_strength_ablation as kl
from rescore_msl_percentile import branch_percentile
from run_decoder_all import DATASETS, METRICS, benchmark_paths, score_streams
from run_swat_clean import STRIDE, WINDOW, fingerprint, range_vus, standard_best_f1
from run_swat_decoder_pair import atomic_json, load_clean_data
from run_swat_masked_decoder import ContextualTemporalMAE
from utils.config import SIGNAL_PHYSICAL_CONFIGS
from utils.profiler import DataCharacteristicProfiler


ARMS = ("legacy", "contextual")


def validate_preset(preset):
    epochs, schedule, patch = (preset[key] for key in ("epochs", "schedule_epochs", "patch"))
    if any(type(value) is not int or value < 1 for value in (epochs, schedule, patch)):
        raise ValueError("Epochs, schedule and patch length must be positive integers")
    if schedule < epochs or WINDOW % patch:
        raise ValueError("Schedule must span training and patch length must divide the window")
    if not all(0 < value <= 1 for value in (preset.get("positive_kl", 0.10), preset["negative_kl"])):
        raise ValueError("KL coefficient magnitudes must be in (0, 1]")
    if preset["fusion"] == "percentile":
        if not np.isfinite(preset["temporal_bias"]) or not 0 <= preset["min_penalty"] <= 1:
            raise ValueError("Invalid percentile-fusion coefficients")
    elif preset["fusion"] != "full":
        raise ValueError("Expected full or percentile fusion")


def initialize(architecture, channels, seed, patch, device, weights_path):
    kl.seed_everything(seed)
    model = kl.build_model(channels, device, weights_path)
    temporal = model.temporal_mae
    if temporal.patch_len != patch:
        model.temporal_mae = type(temporal)(channels, WINDOW, patch).to(device)
    shared = branch.initialization_digest(model)
    if architecture == "contextual":
        with torch.random.fork_rng(devices=[]):
            model.temporal_mae = ContextualTemporalMAE(model.temporal_mae).to(device)
    return model, shared, branch.initialization_digest(model)


def fuse(model, test, device, cfg, weights, preset, batch_size, cache):
    if preset["fusion"] == "full":
        streams = score_streams(model, test, device, cfg, batch_size, cache)
        return branch.score_legacy_variant(streams, weights, cfg, smooth=True)
    streams = score_streams(model, test, device, dict(cfg, damping_scale=0.0), batch_size, cache)
    visual = branch_percentile(streams[0], cfg)
    temporal = branch_percentile(streams[2], cfg, rectify=True)
    return (np.maximum(visual, temporal + preset["temporal_bias"])
            - preset["min_penalty"] * np.minimum(visual, temporal))


def run_pair(dataset, seed, paths, args, preset, device, root, args_data, *, data=None, cache=None):
    if data is None:
        data = load_clean_data(paths) if dataset == "SWaT" else kl.load_dataset(dataset, args.data_root)
    fit, test, labels, windows, channels = data
    cfg = SIGNAL_PHYSICAL_CONFIGS[dataset].copy()
    weights = tuple(map(float, DataCharacteristicProfiler().profile_and_route(fit)["convex_weights"]))
    size = WINDOW + (len(test) - WINDOW) // STRIDE * STRIDE
    test, labels = test[:size], (np.asarray(labels).reshape(-1)[:size] > 0).astype(np.int32)
    if len(labels) != len(test) or np.unique(labels).size != 2:
        raise ValueError(f"{dataset}: invalid test coverage or labels")
    folder = root / dataset / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if cache is None:
        cache = {}
    reports = []
    for architecture in args.decoders:
        print(f"{dataset} seed {seed} {architecture} preset={preset}", flush=True)
        path = folder / f"{architecture}.json"
        scores_path = folder / f"{architecture}.npz"
        checkpoint = folder / f"{architecture}.pt"
        if path.is_file() and scores_path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
        else:
            net, shared, initialized = initialize(
                architecture, channels, seed, preset["patch"], device, args.pretrained_weights
            )
            if reports and reports[0]["shared_initialization"] != shared:
                raise RuntimeError("The two decoders have different shared initial states")
            if checkpoint.is_file():
                branch.restore_trained_weights(net, checkpoint, initialized)
            else:
                kl_training.train_model(net, windows, channels, device, cfg, args_data,
                                        -1, True, cache, preset["negative_kl"], preset.get("positive_kl", 0.10))
                branch.save_trained_weights(net, checkpoint, initialized)
            score = fuse(net, test, device, cfg, weights, preset, args.score_batch_size, cache)
            del net
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if score.shape != labels.shape or not np.isfinite(score).all():
                raise ValueError(f"{dataset}: invalid scores")
            roc, pr = range_vus(score, labels, WINDOW)
            f1 = standard_best_f1(score, labels)
            if not np.isfinite([roc, pr, f1]).all():
                raise ValueError(f"{dataset}: invalid metrics")
            np.savez_compressed(scores_path, labels=labels, scores=score)
            report = {"dataset": dataset, "seed": seed, "decoder": architecture, **preset,
                      "positive_kl": preset.get("positive_kl", 0.10),
                      "score_points": len(labels), "shared_initialization": shared,
                      "fusion_weights": weights if preset["fusion"] == "full" else None,
                      **dict(zip(METRICS, (roc, pr, f1)))}
            atomic_json(path, report)
        if reports and reports[0]["shared_initialization"] != report["shared_initialization"]:
            raise RuntimeError("The saved records have different shared initial states")
        reports.append(report)
        print("  " + " | ".join(f"{key}={report[key]:.5f}" for key in METRICS), flush=True)
    return reports


def export(root, pairs, datasets):
    rows = [report for pair in pairs for report in pair]
    fields = ["dataset", "seed", "decoder", "epochs", "schedule_epochs", "patch", "positive_kl",
              "negative_kl", "fusion", "score_points", *METRICS]
    kl.write_csv(root / "per_seed.csv", [{key: row[key] for key in fields} for row in rows], fields)
    if len(pairs[0]) == 1:
        summary = []
        for dataset in datasets:
            selected = [row for row in rows if row["dataset"] == dataset]
            if not selected:
                continue
            line = {"dataset": dataset, "decoder": selected[0]["decoder"], "n_seeds": len(selected)}
            for key in METRICS:
                values = [row[key] for row in selected]
                line[f"{key}_mean"] = statistics.mean(values)
                line[f"{key}_sd"] = statistics.stdev(values) if len(values) > 1 else None
            summary.append(line)
        kl.write_csv(root / "summary.csv", summary, list(summary[0]))
        return
    deltas = [{"dataset": old["dataset"], "seed": old["seed"],
               **{key: new[key] - old[key] for key in METRICS}} for old, new in pairs]
    kl.write_csv(root / "paired_deltas.csv", deltas, list(deltas[0]))
    summary = []
    for dataset in datasets:
        selected = [pair for pair in pairs if pair[0]["dataset"] == dataset]
        if not selected:
            continue
        row = {"dataset": dataset, "n_seeds": len(selected)}
        for key in METRICS:
            old_values = [old[key] for old, _ in selected]
            new_values = [new[key] for _, new in selected]
            differences = [new - old for old, new in zip(old_values, new_values)]
            for tag, values in (("old", old_values), ("new", new_values), ("delta", differences)):
                row[f"{key}_{tag}_mean"] = statistics.mean(values)
                row[f"{key}_{tag}_sd"] = statistics.stdev(values) if len(values) > 1 else None
            row[f"{key}_seeds_improved"] = sum(value > 0 for value in differences)
        summary.append(row)
    kl.write_csv(root / "summary.csv", summary, list(summary[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle = Path(__file__).resolve().parent
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--presets", type=Path, default=bundle / "tuned_decoder_presets.json")
    parser.add_argument("--datasets", nargs="+", default=["SMAP", "SMD", "MSL", "SWaT", "PSM"],
                        choices=DATASETS)
    decoder_selection = parser.add_mutually_exclusive_group()
    decoder_selection.add_argument("--legacy-only", dest="decoder", action="store_const", const="legacy",
                                   help="Train and score only the original decoder.")
    decoder_selection.add_argument("--contextual-only", dest="decoder", action="store_const", const="contextual",
                                   help="Train and score only the contextual decoder.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--feature-batch-size", type=int, default=4)
    parser.add_argument("--score-batch-size", type=int, default=4)
    parser.add_argument("--pretrained-weights", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-pairs", type=int,
                        help="Pause after this many pairs, while keeping the full plan resumable.")
    args = parser.parse_args()
    args.decoders = [args.decoder] if args.decoder else list(ARMS)
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Datasets and seeds must be unique")
    if min(args.feature_batch_size, args.score_batch_size) < 1:
        parser.error("Batch sizes must be positive")
    if args.stop_after_pairs is not None and args.stop_after_pairs < 1:
        parser.error("--stop-after-pairs must be positive")
    presets = json.loads(args.presets.read_text(encoding="utf-8-sig"))
    for dataset in args.datasets:
        validate_preset(presets[dataset])
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    paths = {name: benchmark_paths(args.data_root, name) for name in args.datasets}
    weights = args.pretrained_weights
    config = {"datasets": args.datasets, "seeds": args.seeds, "decoders": args.decoders,
              "presets": {d: presets[d] for d in args.datasets},
              "device": str(device), "feature_batch_size": args.feature_batch_size,
              "score_batch_size": args.score_batch_size, "torch_version": str(torch.__version__),
              "swat_train_fraction": 0.8,
              "pretrained_weights_sha256": fingerprint(weights) if weights else None,
              "bundle_sha256": {p.name: fingerprint(p) for p in sorted(bundle.glob("*.py"))},
              "data_sha256": {name: {p.name: fingerprint(p) for p in files} for name, files in paths.items()}}
    root = args.output_dir
    lock = root / "config.json"
    if args.resume:
        if not lock.is_file() or json.loads(lock.read_text(encoding="utf-8")) != config:
            parser.error("Resume requires the same configuration, data and code")
    else:
        root.mkdir(parents=True, exist_ok=False)
        atomic_json(lock, config)
    pairs = []
    for seed in args.seeds:
        for dataset in args.datasets:
            preset = presets[dataset]
            training = SimpleNamespace(epochs=preset["epochs"], schedule_epochs=preset["schedule_epochs"],
                                       feature_batch_size=args.feature_batch_size)
            pairs.append(run_pair(dataset, seed, paths[dataset], args, preset, device, root, training))
            export(root, pairs, args.datasets)
            if len(pairs) == args.stop_after_pairs:
                print(f"Paused after {len(pairs)} pair(s) in {root.resolve()}", flush=True)
                return
    print(f"Saved results in {root.resolve()}", flush=True)


if __name__ == "__main__":
    main()
