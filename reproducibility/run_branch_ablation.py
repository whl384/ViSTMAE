import os
import csv
import hashlib
import json
from pathlib import Path
import sys
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from sklearn.preprocessing import MinMaxScaler

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTHONHASHSEED"] = "42"

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from unittest.mock import patch

from models import ultimate_net as model_module
from utils.config import SIGNAL_PHYSICAL_CONFIGS
from utils.profiler import DataCharacteristicProfiler
from utils.data_loader import load_and_preprocess_dataset
from utils.postprocess import calibrate_score, apply_post_processing
from vus.metrics_helper import calc_standard_f1, seed_everything
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from vus.metrics import get_metrics

WINDOW_SIZE = 224
STRIDE = 16
def build_model(channels, device, weights_path):
    if weights_path is None:
        return model_module.UltimateDinoTFMAE(
            ts_channels=channels, ts_length=WINDOW_SIZE, device=device,
        ).to(device)

    from dinov2.hub.backbones import dinov2_vits14

    def load_backbone(target_device):
        return dinov2_vits14(pretrained=True, weights=str(weights_path)).to(
            target_device
        ).eval().requires_grad_(False)

    with patch.object(model_module, "load_FROZEN_dinov2_backbone", load_backbone):
        model = model_module.UltimateDinoTFMAE(
            ts_channels=channels, ts_length=WINDOW_SIZE, device=device,
        )
    return model.to(device)


def ranking_metrics(scores, labels, vus_window=224, skip_vus=False):
    precision, recall, _ = precision_recall_curve(labels, scores)
    _, _, standard_f1 = calc_standard_f1(scores, labels, steps=600)
    result = {
        "ROC_AUC": float(roc_auc_score(labels, scores)),
        "PR_AUC": float(auc(recall, precision)),
        "Average_Precision": float(average_precision_score(labels, scores)),
        "best_f1_oracle": standard_f1,
        "R_AUC_ROC": None,
        "R_AUC_PR": None,
        "VUS_ROC": None,
        "VUS_PR": None,
    }
    if not skip_vus:
        for kind in ("range_auc", "vus"):
            values = get_metrics(scores, labels, metric=kind, slidingWindow=vus_window)
            for key, value in values.items():
                if key in result:
                    result[key] = float(value) if np.isfinite(value) else None
    return result


def initialization_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode("utf-8"))
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def cache_training_features(model, windows, device, batch_size):
    model.eval()
    groups = []
    with torch.no_grad(), autocast():
        for batch in windows.split(batch_size):
            images = model.project_to_dinov2_space(batch.to(device, non_blocking=True))
            groups.append(model.dinov2_extractor(images).clone())
    return torch.cat(groups)


def test_features_for_batch(model, batch, batch_index, cache, populate):
    if populate:
        images = model.project_to_dinov2_space(batch)
        # The CLS output can be a view into the complete token tensor.
        cache.append(model.dinov2_extractor(images).clone())
    return cache[batch_index]


def save_trained_weights(model, path, initial_state):
    weights = {name: value.detach().cpu() for name, value in model.state_dict().items()
               if not name.startswith("dinov2_extractor.")}
    temporary = path.with_suffix(".tmp")
    torch.save({"weights": weights, "initial_state": initial_state}, temporary)
    temporary.replace(path)


def restore_trained_weights(model, path, initial_state):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["initial_state"] != initial_state:
        raise ValueError(f"{path}: model initialization differs from the saved run")
    current = model.state_dict()
    expected = {name for name in current if not name.startswith("dinov2_extractor.")}
    if set(checkpoint["weights"]) != expected:
        raise ValueError(f"{path}: model state does not match the saved checkpoint")
    current.update(checkpoint["weights"])
    model.load_state_dict(current)


def score_legacy_variant(streams, weights, cfg, smooth):
    v, spatial, temporal = (
        calibrate_score(stream, center_weight=cfg["center_weight"]) if weight > 0 else 0.0
        for stream, weight in zip(streams, weights)
    )
    rectify = cfg["rectify_ratio"]
    spatial = rectify * np.maximum(0.0, spatial) + (1.0 - rectify) * spatial
    temporal = rectify * np.maximum(0.0, temporal) + (1.0 - rectify) * temporal
    w_v, w_s, w_t = weights
    fused = w_v * v + w_s * spatial + w_t * temporal
    q = cfg["baseline_quantile"]
    baseline = (1.0 - rectify) * (np.percentile(fused, q) if q > 0 else np.min(fused))
    fused = np.log1p(np.maximum(0.0, fused - baseline) + 1e-5)
    scores = apply_post_processing(fused, cfg) if smooth else fused
    scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    return (np.zeros_like(scores) if scores.max() - scores.min() < 1e-8 else
            MinMaxScaler((0, 1)).fit_transform(scores.reshape(-1, 1)).ravel())




def load_dataset(dataset, root):
    direct = root / dataset
    source = direct if (direct / f"{dataset}_train.npy").is_file() else root
    train, test, labels, windows, channels = load_and_preprocess_dataset(
        dataset, str(source), WINDOW_SIZE,
    )
    if len(windows) < 4 or len(test) < WINDOW_SIZE or np.asarray(labels).size != len(test):
        raise ValueError(f"{dataset}: insufficient windows or mismatched test labels")
    # Guard against the test-as-train fallback found in older copies of the loader.
    if train.shape == test.shape:
        mean = np.mean(train, axis=0, keepdims=True)
        scale = np.std(train, axis=0, keepdims=True)
        normalized_train = (train - mean) / np.where(scale < 1e-4, 1.0, scale)
        if np.array_equal(test, normalized_train):
            raise ValueError(f"{dataset}: training split is identical to the test split")
    return train, test, np.asarray(labels).reshape(-1), windows, channels


def write_csv(path, rows, fields):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


ARMS = ("full", "without_temporal", "without_spatial")


def train_model(model, windows, channels, device, cfg, args, arm, cache):
    use_temporal = arm != "without_temporal"
    use_spatial = arm != "without_spatial"
    batch_size, accumulation = 4, 8
    batches = len(windows) // batch_size

    auxiliary_groups = []
    if use_spatial:
        auxiliary_groups.append({"params": model.spatial_mae.parameters()})
    if use_temporal:
        auxiliary_groups.append({"params": model.dino_to_ts.parameters()})
    optimizers = [torch.optim.AdamW(auxiliary_groups, lr=4e-4, weight_decay=0.04)]
    if use_temporal:
        optimizers.append(torch.optim.AdamW(model.temporal_mae.parameters(), lr=4e-4, weight_decay=0.03))
        if "train" not in cache:
            print("  caching frozen DINOv2 training features", flush=True)
            cache["train"] = cache_training_features(
                model, windows[:batches * batch_size], device, args.feature_batch_size,
            )
    schedulers = [
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
        for opt in optimizers
    ]
    scaler = GradScaler()
    model.train()
    for epoch in range(args.epochs):
        order = list(range(batches))
        random.shuffle(order)
        warmup = min(1.0, (epoch + 1) / 3.0)
        for step, index in enumerate(order, start=1):
            start = index * batch_size
            stop = start + batch_size
            x = windows[start:stop].to(device, non_blocking=True)
            with autocast():
                temporal_loss = spatial_loss = projector_loss = 0.0
                if use_temporal:
                    prediction, temporal_loss = model.temporal_mae(x, mask_ratio=0.75, is_training=True)
                if use_spatial:
                    _, spatial_loss, _ = model.spatial_mae(x, mask_ratio=0.40, is_training=True)
                if use_temporal:
                    cached = cache["train"][start:stop].to(device, non_blocking=True)
                    visual = model.dino_to_ts(cached).view(-1, channels, WINDOW_SIZE)
                    positive_kl = model.compute_symmetric_kld(prediction.detach(), visual, 1.0)
                    projector_loss = 0.1 * torch.clamp(positive_kl * warmup, -10.0, 10.0)
                loss = projector_loss + cfg["spatial_loss_weight"] * spatial_loss + temporal_loss
            scaler.scale(loss / accumulation).backward()

            if use_temporal:
                with autocast():
                    prediction_adv, _ = model.temporal_mae(x, mask_ratio=0.75, is_training=True)
                    negative_kl = -model.compute_symmetric_kld(prediction_adv, visual.detach(), 1.0)
                    loss_adv = 0.1 * torch.clamp(negative_kl * warmup, -10.0, 10.0) / accumulation
                scaler.scale(loss_adv).backward()

            if step % accumulation == 0 or step == batches:
                for optimizer in optimizers:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                for optimizer in optimizers:
                    scaler.step(optimizer)
                scaler.update()
                for optimizer in optimizers:
                    optimizer.zero_grad()

        for scheduler in schedulers:
            scheduler.step()
        print(f"  epoch {epoch + 1}/{args.epochs} complete", flush=True)


def residual_score(reconstruction, x, core, context, ratio):
    top = torch.topk((reconstruction - x) ** 2, k=context, dim=1).values
    return ratio * top[:, :core].mean(dim=1) + (1.0 - ratio) * top.mean(dim=1)


def score_streams(model, test, channels, device, cfg, args, arm, cache):
    model.eval()
    use_temporal = arm != "without_temporal"
    use_spatial = arm != "without_spatial"
    core = min(cfg["top_k_core"], channels)
    context = min(cfg["top_k_context"], channels)
    ratio = cfg["pooling_ratio"]
    test_tensor = torch.as_tensor(test, dtype=torch.float32, device=device)
    starts = np.arange(0, len(test) - WINDOW_SIZE + 1, STRIDE)
    offsets = np.arange(WINDOW_SIZE)
    length = int(starts[-1] + WINDOW_SIZE)
    sums = np.zeros((3, length), dtype=np.float32)
    counts = np.zeros(length, dtype=np.float32)
    feature_cache = cache.setdefault("test", [])
    populate = not feature_cache
    print("  scoring test windows", flush=True)

    with torch.no_grad(), autocast():
        for start in range(0, len(starts), args.score_batch_size):
            batch_starts = starts[start:start + args.score_batch_size]
            x = torch.stack([test_tensor[i:i + WINDOW_SIZE].T for i in batch_starts])
            scores = {}
            if use_temporal:
                temporal, _ = model.temporal_mae(x, mask_ratio=0.0, is_training=False)
                scores[2] = residual_score(temporal, x, core, context, ratio)
            if use_spatial:
                spatial, _, _ = model.spatial_mae(x, mask_ratio=0.0, is_training=False)
                scores[1] = residual_score(spatial, x, core, context, ratio)
            if use_temporal:
                features = test_features_for_batch(
                    model, x, start // args.score_batch_size, feature_cache, populate,
                )
                visual = model.dino_to_ts(features).view(-1, channels, WINDOW_SIZE)
                p = torch.softmax(temporal.float().clamp(-20.0, 20.0), dim=-1)
                q = torch.softmax(visual.float().clamp(-20.0, 20.0), dim=-1)
                scores[0] = (p * ((p + 1e-5).log() - (q + 1e-5).log())).sum(dim=1)

            damping = cfg["damping_scale"]
            if damping > 0.0:
                change = (x[:, :, 1:] - x[:, :, :-1]).abs()
                change = F.pad(change, (1, 0), mode="replicate").amax(dim=1)
                gate = 1.0 / (1.0 + damping * change)
            else:
                gate = 1.0
            index = (batch_starts[:, None] + offsets).ravel()
            for stream, value in scores.items():
                np.add.at(sums[stream], index, (value * gate).float().cpu().numpy().ravel())
            np.add.at(counts, index, 1.0)

    return sums / np.maximum(counts, 1e-8)


def active_weights(weights, dropped):
    remaining = np.asarray(weights, dtype=float).copy()
    remaining[list(dropped)] = 0.0
    if remaining.sum() <= 0:
        raise ValueError("The remaining score streams have zero profiler weight")
    return tuple((remaining / remaining.sum()).tolist())


def score_modes(arm, weights, include_controls):
    modes = {arm: weights}
    if arm == "without_temporal":
        modes[arm] = (0.0, 1.0, 0.0)
    elif arm == "without_spatial":
        modes[arm] = active_weights(weights, (1,))
    elif include_controls:
        modes["without_temporal_score_only"] = active_weights(weights, (2,))
        modes["without_spatial_score_only"] = active_weights(weights, (1,))
    return modes


def run_arm(dataset, seed, arm, data, weights, cfg, device, args, cache, folder, expected_init):
    test, labels, windows, channels = data
    seed_everything(seed)
    model = build_model(channels, device, args.pretrained_weights)
    init = initialization_digest(model)
    if expected_init is not None and init != expected_init:
        raise RuntimeError("Arms did not start from the same initialization")
    if arm == "without_temporal":
        model.temporal_mae.requires_grad_(False)
        model.dino_to_ts.requires_grad_(False)
        model.dinov2_extractor = torch.nn.Identity()
    elif arm == "without_spatial":
        model.spatial_mae.requires_grad_(False)

    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / f"{arm}.pt"
    report_path = folder / f"{arm}.json"
    scores_path = folder / f"{arm}.npz"
    if args.resume and all(path.is_file() for path in (checkpoint, report_path, scores_path)):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["trainable_init_sha256"] != init:
            raise ValueError(f"{report_path}: mismatched model initialization")
        print("  reusing completed scores", flush=True)
        return init, report["metrics"]
    if checkpoint.is_file():
        restore_trained_weights(model, checkpoint, init)
        print("  restored training checkpoint", flush=True)
    else:
        train_model(model, windows, channels, device, cfg, args, arm, cache)
        save_trained_weights(model, checkpoint, init)
    streams = score_streams(model, test, channels, device, cfg, args, arm, cache)
    covered_labels = (labels[:streams.shape[1]] > 0).astype(np.int32)
    if np.unique(covered_labels).size != 2:
        raise ValueError(f"{dataset}: covered test labels require both classes")
    metrics, scores = {}, {}
    modes = score_modes(arm, weights, args.score_only_controls)
    for name, fusion_weights in modes.items():
        score = score_legacy_variant(streams, fusion_weights, cfg, smooth=True)
        scores[name] = score
        metrics[name] = ranking_metrics(score, covered_labels, WINDOW_SIZE, args.skip_vus)
        formatted = " | ".join(
            f"{key}={metrics[name][key]:.5f}"
            for key in ("VUS_ROC", "best_f1_oracle", "VUS_PR") if metrics[name][key] is not None
        )
        print(f"  {name}: {formatted or metrics[name]}", flush=True)
    np.savez_compressed(scores_path, labels=covered_labels, **scores,
                        visual=streams[0], spatial=streams[1], temporal=streams[2])
    report = {
        "dataset": dataset, "seed": seed, "arm": arm,
        "trainable_init_sha256": init, "n_scored": int(covered_labels.size),
        "weights_visual_spatial_temporal": modes, "metrics": metrics,
    }
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(report_path)
    return init, metrics


def summarize(rows, group_field):
    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row[group_field]), []).append(row)
    report = []
    for (dataset, name), grouped_rows in groups.items():
        summary = {"dataset": dataset, group_field: name, "n_seeds": len(grouped_rows)}
        for key in grouped_rows[0]:
            if key in {"dataset", "seed", group_field}:
                continue
            values = [row[key] for row in grouped_rows if row[key] is not None]
            summary[f"{key}_mean"] = float(np.mean(values)) if values else None
            summary[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        report.append(summary)
    return report


def main():
    parser = argparse.ArgumentParser(description="Paired ViST-MAE temporal/spatial branch ablation.")
    parser.add_argument("--datasets", nargs="+", choices=("SMD", "SMAP"), default=["SMD", "SMAP"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--data-root", type=Path, default=Path(PROJECT_DIR) / "dataset")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--feature-batch-size", type=int, default=4)
    parser.add_argument("--score-batch-size", type=int, default=4)
    parser.add_argument("--score-only-controls", action="store_true")
    parser.add_argument("--skip-vus", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained-weights", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.feature_batch_size, args.score_batch_size) < 1:
        parser.error("Epochs and batch sizes must be positive.")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Datasets and seeds must be unique.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if args.pretrained_weights is not None:
        args.pretrained_weights = args.pretrained_weights.resolve()
        if not args.pretrained_weights.is_file():
            parser.error("The pretrained weights file does not exist.")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key not in {"resume", "output_dir"}}
    config.update(window=WINDOW_SIZE, stride=STRIDE, kl_weight=0.1, torch_version=str(torch.__version__))
    config_path = args.output_dir / "config.json"
    if args.resume:
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
            parser.error("--resume requires the same experiment settings in an existing output directory.")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows, deltas = [], []
    for dataset in args.datasets:
        train, test, labels, windows, channels = load_dataset(dataset, args.data_root)
        weights = tuple(map(float, DataCharacteristicProfiler().profile_and_route(train)["convex_weights"]))
        cfg = SIGNAL_PHYSICAL_CONFIGS[dataset].copy()
        for seed in args.seeds:
            folder = args.output_dir / dataset / f"seed{seed}"
            initial, cache, all_metrics = None, {}, {}
            for arm in ARMS:
                print(f"{dataset} seed {seed}: {arm}", flush=True)
                initial, metrics = run_arm(dataset, seed, arm, (test, labels, windows, channels),
                                           weights, cfg, device, args, cache, folder, initial)
                all_metrics.update(metrics)
                for name, values in metrics.items():
                    rows.append({"dataset": dataset, "seed": seed, "arm": name, **values})
                write_csv(args.output_dir / "per_seed.csv", rows, list(rows[0]))
            for name, values in all_metrics.items():
                if name == "full":
                    continue
                difference = {
                    key: value - values[key] if value is not None and values[key] is not None else None
                    for key, value in all_metrics["full"].items()
                }
                deltas.append({"dataset": dataset, "seed": seed, "contrast": f"full_minus_{name}", **difference})
            write_csv(args.output_dir / "paired_deltas.csv", deltas, list(deltas[0]))
    for filename, entries, field in (
        ("summary.csv", rows, "arm"), ("paired_summary.csv", deltas, "contrast"),
    ):
        summary = summarize(entries, field)
        write_csv(args.output_dir / filename, summary, list(summary[0]))
    print(f"Results saved in {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
