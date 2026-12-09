"""Run the contextual decoder across the five ViST-MAE datasets."""
import argparse
import gc
import json
from pathlib import Path
import sys

# Keep bundled launchers first and local ViST-MAE ahead of installed packages.
for project in (Path(__file__).resolve().parent.parent, Path.cwd()):
    if (project / "models" / "ultimate_net.py").is_file() and (project / "utils" / "config.py").is_file():
        sys.path.insert(1, str(project))
        break

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.nn import functional as F

import run_branch_ablation as branch
from run_swat_clean import WINDOW, STRIDE, fingerprint
from run_swat_decoder_ablation import fusion_weights, read_metric_rows, train_model
from run_swat_decoder_pair import atomic_json, load_clean_data, make_model
from utils.config import SIGNAL_PHYSICAL_CONFIGS
from utils.profiler import DataCharacteristicProfiler


DATASETS = ("SMD", "SMAP", "MSL", "SWaT", "PSM")
ARMS = {
    "contextual_full_kl": ("contextual", "full"),
    "legacy_full_kl": ("legacy", "full"),
    "contextual_no_kl": ("contextual", "no_adversarial"),
}
METRICS = ("VUS_ROC", "VUS_PR", "standard_Best_F1")


def benchmark_paths(root, dataset):
    filenames = [f"{dataset}_{part}.npy" for part in ("train", "test", "test_label")]
    for area in (root / dataset, root):
        paths = [area / name for name in filenames]
        if all(path.is_file() for path in paths):
            return paths
    raise FileNotFoundError(f"{dataset}: missing train, test or test-label NPY under {root}")


@torch.inference_mode()
def score_streams(model, test, device, cfg, score_batch, cache):
    model.eval()
    channels = test.shape[1]
    core = min(cfg["top_k_core"], channels)
    context = min(cfg["top_k_context"], channels)
    ratio = cfg["pooling_ratio"]
    values = torch.as_tensor(test, dtype=torch.float32, device=device)
    starts = np.arange(0, len(test) - WINDOW + 1, STRIDE)
    offsets = np.arange(WINDOW)
    counts = np.zeros(len(test), dtype=np.float32)
    sums = np.zeros((3, len(test)), dtype=np.float32)
    features = cache.setdefault("test", [])
    populate = not features

    with autocast():
        for first in range(0, len(starts), score_batch):
            positions = starts[first:first + score_batch]
            batch = torch.stack([values[i:i + WINDOW].T for i in positions])
            temporal, _ = model.temporal_mae(batch, mask_ratio=0.0, is_training=False)
            spatial, _, _ = model.spatial_mae(batch, mask_ratio=0.0, is_training=False)
            batch_index = first // score_batch
            if populate:
                feats = model.dinov2_extractor(model.project_to_dinov2_space(batch))
                features.append(feats.detach().cpu().clone())
            visual = model.dino_to_ts(features[batch_index].to(device, non_blocking=True)).view(-1, channels, WINDOW)
            p = temporal.float().clamp(-20, 20).softmax(dim=-1)
            q = visual.float().clamp(-20, 20).softmax(dim=-1)
            kl = (p * ((p + 1e-5).log() - (q + 1e-5).log())).sum(dim=1)
            spatial_score = branch.residual_score(spatial, batch, core, context, ratio)
            temporal_score = branch.residual_score(temporal, batch, core, context, ratio)
            damping = cfg["damping_scale"]
            if damping > 0:
                change = (batch[:, :, 1:] - batch[:, :, :-1]).abs()
                change = F.pad(change, (1, 0), mode="replicate").amax(dim=1)
                gate = 1.0 / (1.0 + damping * change)
            else:
                gate = 1.0
            idx = (positions[:, None] + offsets).ravel()
            for acc, stream in zip(sums, (kl, spatial_score, temporal_score)):
                np.add.at(acc, idx, (stream * gate).float().cpu().numpy().ravel())
            np.add.at(counts, idx, 1.0)
            if (batch_index + 1) % 500 == 0:
                print(f"  scored {min(first+score_batch,len(starts)):,}/{len(starts):,} windows", flush=True)
    if (counts <= 0).any():
        raise ValueError("Some test samples were not covered by windows")
    return sums / counts


def previous_checkpoint(dataset, arm, args, data_hashes, source_hashes):
    if args.reuse_root is None or dataset not in ("SMD", "SWaT"):
        return None
    path = args.reuse_root / f"{dataset.lower()}_decoder_seed{args.seed}_{args.epochs}ep"
    setup_path = path / "config.json"
    checkpoint = path / f"{arm}.pt"
    if not setup_path.is_file() or not checkpoint.is_file():
        return None
    setup = json.loads(setup_path.read_text(encoding="utf-8"))
    required = {
        "dataset": dataset, "data_sha256": data_hashes, "epochs": args.epochs, "seed": args.seed,
        "torch_version": str(torch.__version__), "feature_batch_size": args.feature_batch_size,
    }
    if dataset == "SWaT":
        required["train_prefix_fraction"] = 0.8
    dependencies = ("run_branch_ablation.py", "run_swat_masked_decoder.py",
                    "run_swat_clean.py", "run_swat_decoder_ablation.py")
    matching_code = all(setup.get("source_sha256", {}).get(name) == source_hashes[name]
                        for name in dependencies)
    if not matching_code or any(setup.get(key) != value for key, value in required.items()):
        print(f"  Existing run differs from this protocol, training afresh: {path}", flush=True)
        return None
    if setup.get("arms", {}).get(arm) != list(ARMS[arm]):
        return None
    return checkpoint


def run_arm(dataset, arm, folder, args, data, device, cfg, weights, cache, data_hashes, source_hashes,
            expected_shared, expected_contextual):
    windows, test, labels, channels = data
    architecture, recipe = ARMS[arm]
    report = folder / f"{arm}.json"
    scores_path = folder / f"{arm}_scores.npz"
    if args.resume and report.is_file() and scores_path.is_file():
        existing = json.loads(report.read_text(encoding="utf-8"))
        with np.load(scores_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["labels"], labels):
                raise ValueError(f"{dataset} {arm}: stored test labels differ")
        print(f"  reused completed {dataset} {arm}", flush=True)
        return existing["metrics"], existing["shared_initial_state"], existing["initial_state"]

    model, shared, initialized = make_model(channels, device, args.seed, architecture)
    if expected_shared is not None and shared != expected_shared:
        raise ValueError("Shared model initialization differs across arms")
    if architecture == "contextual" and expected_contextual is not None and initialized != expected_contextual:
        raise ValueError("Contextual decoder initialization differs across arms")
    if recipe == "no_adversarial":
        model.dino_to_ts.requires_grad_(False)
    local = folder / f"{arm}.pt"
    checkpoint = local if local.is_file() else previous_checkpoint(dataset, arm, args, data_hashes, source_hashes)
    if checkpoint is not None:
        branch.restore_trained_weights(model, checkpoint, initialized)
        print(f"  loaded {checkpoint.resolve()}", flush=True)
    else:
        train_model(model, windows, channels, device, cfg, args, recipe, cache)
        branch.save_trained_weights(model, local, initialized)
        checkpoint = local
    raw = score_streams(model, test, device, cfg, args.score_batch_size, cache)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    scores = {
        "full_fusion": branch.score_legacy_variant(raw, weights, cfg, smooth=True),
        "reconstruction_only": branch.score_legacy_variant(raw, fusion_weights(weights, (0,)), cfg, smooth=True),
    }
    metrics = []
    for row in read_metric_rows(scores, labels):
        metrics.append({"dataset": dataset, "seed": args.seed, "epochs": args.epochs, "arm": arm,
                        "score": row["method"], **{key: row[key] for key in METRICS}})
    np.savez_compressed(scores_path, labels=labels, **scores)
    atomic_json(report, {
        "metrics": metrics, "checkpoint": str(checkpoint.resolve()), "n_scored": len(labels),
        "shared_initial_state": shared, "initial_state": initialized,
        "weights_visual_spatial_temporal": list(weights),
    })
    return metrics, shared, initialized


def append_comparisons(path, rows, differences):
    index = {(row["arm"], row["score"]): row for row in rows}
    contrasts = (("decoder_given_kl", "legacy_full_kl"), ("kl_given_decoder", "contextual_no_kl"))
    for tag, reference in contrasts:
        for score in ("full_fusion", "reconstruction_only"):
            full = index.get(("contextual_full_kl", score))
            other = index.get((reference, score))
            if full is not None and other is not None:
                differences.append({"dataset": full["dataset"], "contrast": tag, "score": score,
                                    **{key: full[key] - other[key] for key in METRICS}})
    if differences:
        branch.write_csv(path, differences, list(differences[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reuse-root", type=Path, help="Look for audited SMD and SWaT decoder-pair checkpoints.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=["contextual_full_kl"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--feature-batch-size", type=int, default=4)
    parser.add_argument("--score-batch-size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.feature_batch_size, args.score_batch_size) < 1:
        parser.error("Epochs and batch sizes must be positive")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.arms)) != len(args.arms):
        parser.error("Datasets and arms must be unique")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    source = Path(__file__).resolve().parent
    source_hashes = {filename: fingerprint(source / filename) for filename in (
        "run_decoder_all.py", "run_branch_ablation.py", "run_swat_masked_decoder.py",
        "run_swat_clean.py", "run_swat_decoder_ablation.py", "run_swat_decoder_pair.py",
    )}
    all_paths = {name: benchmark_paths(args.data_root, name) for name in args.datasets}
    all_hashes = {name: {path.name: fingerprint(path) for path in paths} for name, paths in all_paths.items()}
    config = {"datasets": args.datasets, "arms": args.arms, "seed": args.seed, "epochs": args.epochs,
              "device": str(device), "torch_version": str(torch.__version__), "source_sha256": source_hashes,
              "feature_batch_size": args.feature_batch_size, "score_batch_size": args.score_batch_size,
              "data_sha256": all_hashes, "swat_normal_train_fraction": 0.8,
              "reuse_root": str(args.reuse_root.resolve()) if args.reuse_root else None}
    output = args.output_dir
    config_path = output / "config.json"
    if args.resume:
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
            parser.error("Resume requires the same data, experiment settings and code")
    else:
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(config_path, config)

    all_rows, differences = [], []
    for dataset, paths in all_paths.items():
        if dataset == "SWaT":
            train, test, labels, windows, channels = load_clean_data(paths)
        else:
            train, test, labels, windows, channels = branch.load_dataset(dataset, args.data_root)
        cfg = SIGNAL_PHYSICAL_CONFIGS[dataset].copy()
        weights = tuple(map(float, DataCharacteristicProfiler().profile_and_route(train)["convex_weights"]))
        size = WINDOW + (len(test) - WINDOW) // STRIDE * STRIDE
        test, labels = test[:size], (labels[:size] > 0).astype(np.int32)
        if len(labels) != len(test) or np.unique(labels).size != 2:
            raise ValueError(f"{dataset}: invalid test labels")
        folder = output / dataset / f"seed{args.seed}"
        folder.mkdir(parents=True, exist_ok=True)
        cache, rows = {}, []
        shared, contextual = None, None
        for arm in args.arms:
            print(f"{dataset} seed {args.seed}: {arm}", flush=True)
            metrics, arm_shared, initialized = run_arm(
                dataset, arm, folder, args, (windows, test, labels, channels), device, cfg, weights,
                cache, all_hashes[dataset], source_hashes, shared, contextual,
            )
            if shared is not None and arm_shared != shared:
                raise ValueError("Recorded arms have different shared initializations")
            shared = arm_shared
            if ARMS[arm][0] == "contextual":
                if contextual is not None and initialized != contextual:
                    raise ValueError("Recorded arms have different contextual initializations")
                contextual = initialized
            rows.extend(metrics)
            all_rows.extend(metrics)
            branch.write_csv(output / "metrics.csv", all_rows, list(all_rows[0]))
        append_comparisons(output / "paired_deltas.csv", rows, differences)
        del cache, train, test, labels, windows
        gc.collect()
    print(f"Saved results in {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
