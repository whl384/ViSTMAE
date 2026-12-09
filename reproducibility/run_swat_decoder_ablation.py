"""Matched SWaT ablations for the contextual ViST-MAE decoder."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
import random

import run_branch_ablation as branch
from run_swat_clean import WINDOW, STRIDE, fingerprint, load_matrix, paths_for, range_vus, standard_best_f1
from run_swat_masked_decoder import ContextualTemporalMAE, save_events
from utils.config import SIGNAL_PHYSICAL_CONFIGS
from utils.profiler import DataCharacteristicProfiler


# Positive KL, negative KL, temporal reconstruction loss, spatial reconstruction loss.
SETTINGS = {
    "full": (True, True, True, True),
    "no_adversarial": (False, False, True, True),
    "no_negative_kl": (True, False, True, True),
    "no_positive_kl": (False, True, True, True),
    "no_temporal_reconstruction": (True, True, False, True),
    "no_spatial_reconstruction": (True, True, True, False),
}
METRICS = ("VUS_ROC", "VUS_PR", "standard_Best_F1")


def train_model(model, windows, channels, device, cfg, args, arm, cache):
    positive, negative, temporal, spatial = SETTINGS[arm]
    batch_size, accumulation = 4, 8
    batches = len(windows) // batch_size
    auxiliary_groups = []
    if spatial:
        auxiliary_groups.append({"params": model.spatial_mae.parameters()})
    if positive:
        auxiliary_groups.append({"params": model.dino_to_ts.parameters()})
    auxiliary = torch.optim.AdamW(auxiliary_groups, lr=4e-4, weight_decay=0.04)
    temporal_opt = torch.optim.AdamW(model.temporal_mae.parameters(), lr=4e-4, weight_decay=0.03)
    optimizers = (auxiliary, temporal_opt)
    if (positive or negative) and "train" not in cache:
        print("  Caching frozen DINOv2 training features", flush=True)
        cache["train"] = branch.cache_training_features(
            model, windows[:batches * batch_size], device, args.feature_batch_size,
        ).cpu()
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
                if temporal or positive:
                    prediction, original_loss = model.temporal_mae(x, mask_ratio=0.75, is_training=True)
                    if temporal:
                        temporal_loss = original_loss
                if spatial:
                    _, spatial_loss, _ = model.spatial_mae(x, mask_ratio=0.40, is_training=True)
                if positive or negative:
                    mapped = model.dino_to_ts(cache["train"][start:stop].to(device, non_blocking=True))
                    visual = mapped.view(-1, channels, WINDOW)
                if positive:
                    kl = model.compute_symmetric_kld(prediction.detach(), visual, 1.0)
                    projector_loss = 0.1 * torch.clamp(kl * warmup, -10.0, 10.0)
                loss = projector_loss + cfg["spatial_loss_weight"] * spatial_loss + temporal_loss
            scaler.scale(loss / accumulation).backward()

            if negative:
                with autocast():
                    prediction_adv, _ = model.temporal_mae(x, mask_ratio=0.75, is_training=True)
                    kl = -model.compute_symmetric_kld(prediction_adv, visual.detach(), 1.0)
                    loss_adv = 0.1 * torch.clamp(kl * warmup, -10.0, 10.0) / accumulation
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


def build_matched(channels, device, seed, original_init):
    branch.seed_everything(seed)
    model = branch.build_model(channels, device, None)
    if branch.initialization_digest(model) != original_init:
        raise ValueError("Shared initialization differs from the audited SWaT baseline")
    with torch.random.fork_rng(devices=[]):
        model.temporal_mae = ContextualTemporalMAE(model.temporal_mae).to(device)
    return model


@torch.inference_mode()
def score_unmasked(model, test, device, args, cfg, arm, cache):
    model.eval()
    use_spatial = SETTINGS[arm][3]
    use_temporal_residual = SETTINGS[arm][2]
    if cfg["damping_scale"] != 0:
        raise ValueError("Expected the audited SWaT zero-damping score configuration")
    channels = test.shape[1]
    core = min(cfg["top_k_core"], channels)
    context = min(cfg["top_k_context"], channels)
    ratio = cfg["pooling_ratio"]
    values = torch.as_tensor(test, dtype=torch.float32, device=device)
    starts = np.arange(0, len(test) - WINDOW + 1, STRIDE)
    offsets = np.arange(WINDOW)
    length = int(starts[-1]) + WINDOW
    sums = np.zeros((3, length), dtype=np.float32)
    counts = np.zeros(length, dtype=np.float32)
    features = cache.setdefault("test", [])
    populate = not features
    with autocast():
        for first in range(0, len(starts), args.score_batch_size):
            positions = starts[first:first + args.score_batch_size]
            batch = torch.stack([values[i:i + WINDOW].T for i in positions])
            temporal, _ = model.temporal_mae(batch, mask_ratio=0.0, is_training=False)
            values_by_branch = {}
            if use_spatial:
                spatial, _, _ = model.spatial_mae(batch, mask_ratio=0.0, is_training=False)
                values_by_branch[1] = branch.residual_score(spatial, batch, core, context, ratio)
            if use_temporal_residual:
                values_by_branch[2] = branch.residual_score(temporal, batch, core, context, ratio)
            batch_index = first // args.score_batch_size
            if populate:
                representation = model.dinov2_extractor(model.project_to_dinov2_space(batch))
                features.append(representation.detach().cpu().clone())
            visual = model.dino_to_ts(features[batch_index].to(device, non_blocking=True)).view(-1, channels, WINDOW)
            p = temporal.float().clamp(-20, 20).softmax(dim=-1)
            q = visual.float().clamp(-20, 20).softmax(dim=-1)
            values_by_branch[0] = (p * ((p + 1e-5).log() - (q + 1e-5).log())).sum(dim=1)
            idx = (positions[:, None] + offsets).ravel()
            for stream, score in values_by_branch.items():
                np.add.at(sums[stream], idx, score.float().cpu().numpy().ravel())
            np.add.at(counts, idx, 1.0)
            if (batch_index + 1) % 500 == 0:
                print(f"  scored {min(first+args.score_batch_size,len(starts)):,}/{len(starts):,} windows",
                      flush=True)
    return sums / counts


def fusion_weights(weights, excluded=()):
    result = np.asarray(weights, dtype=np.float64).copy()
    result[list(excluded)] = 0.0
    if result.sum() <= 0:
        raise ValueError("No nonzero profiler weights remain for this score")
    return tuple(result / result.sum())


def score_modes(arm, streams, weights, cfg):
    if arm == "no_temporal_reconstruction":
        modes = {arm: fusion_weights(weights, (2,))}
    elif arm == "no_spatial_reconstruction":
        modes = {arm: fusion_weights(weights, (1,))}
    else:
        modes = {arm: weights, f"{arm}_reconstruction_scores_only": fusion_weights(weights, (0,))}
    if arm == "full":
        modes.update(
            no_temporal_score_only=fusion_weights(weights, (2,)),
            no_spatial_score_only=fusion_weights(weights, (1,)),
        )
    return {name: branch.score_legacy_variant(streams, mix, cfg, smooth=True) for name, mix in modes.items()}


def read_metric_rows(scores, labels):
    rows = []
    for name, score in scores.items():
        if score.shape != labels.shape or not np.isfinite(score).all():
            raise ValueError(f"{name}: invalid or misaligned scores")
        roc, pr = range_vus(score, labels, WINDOW)
        f1 = standard_best_f1(score, labels)
        rows.append({"method": name, "VUS_ROC": roc, "VUS_PR": pr, "standard_Best_F1": f1})
        print(f"  {name}: VUS-ROC={roc:.5f} | VUS-PR={pr:.5f} | Best-F1={f1:.5f}", flush=True)
    return rows


def write_deltas(path, by_name):
    contrasts = (
        ("adversarial_pair", "full", "no_adversarial"),
        ("negative_given_positive", "full", "no_negative_kl"),
        ("positive_given_negative", "full", "no_positive_kl"),
        ("positive_without_negative", "no_negative_kl", "no_adversarial"),
        ("negative_without_positive", "no_positive_kl", "no_adversarial"),
        ("temporal_reconstruction", "full", "no_temporal_reconstruction"),
        ("spatial_reconstruction", "full", "no_spatial_reconstruction"),
        ("temporal_score_only", "full", "no_temporal_score_only"),
        ("spatial_score_only", "full", "no_spatial_score_only"),
        ("adversarial_reconstruction_scores", "full_reconstruction_scores_only",
         "no_adversarial_reconstruction_scores_only"),
    )
    rows = []
    for contrast, full, ablated in contrasts:
        if full in by_name and ablated in by_name:
            rows.append({"contrast": contrast, "enabled": full, "disabled": ablated,
                         **{key: by_name[full][key] - by_name[ablated][key] for key in METRICS}})
    if rows:
        branch.write_csv(path, rows, list(rows[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--baseline-run", required=True, type=Path, help="Audited clean ViST-MAE run")
    parser.add_argument("--decoder-run", required=True, type=Path, help="Completed contextual decoder run")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score-batch-size", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    train_path, test_path, label_path = paths_for(args.data_root)
    audit = json.loads((args.baseline_run / "audit.json").read_text(encoding="utf-8"))
    decoder_audit = json.loads((args.decoder_run / "config.json").read_text(encoding="utf-8"))
    train_sha = fingerprint(train_path)
    baseline_checkpoint = args.baseline_run / "vistmae.pt"
    decoder_checkpoint = args.decoder_run / "masked_decoder.pt"
    baseline_sha = fingerprint(baseline_checkpoint)
    if (not audit["with_vistmae"] or train_sha != audit["data_sha256"][train_path.name]
            or train_sha != decoder_audit["training_sha256"]
            or baseline_sha != decoder_audit["reference_checkpoint_sha256"]
            or any(audit[key] != decoder_audit[key] for key in ("seed", "epochs", "n_fit", "n_scored"))):
        raise ValueError("The decoder and original audited training protocol do not match")
    args.epochs = decoder_audit["epochs"]
    args.feature_batch_size = decoder_audit["feature_batch_size"]
    if args.score_batch_size is None:
        args.score_batch_size = decoder_audit["score_batch_size"]
    if args.score_batch_size < 1:
        parser.error("--score-batch-size must be positive")
    seed = audit["seed"]
    setup = {
        "train_sha256": train_sha, "baseline_checkpoint_sha256": baseline_sha,
        "decoder_checkpoint_sha256": fingerprint(decoder_checkpoint),
        "runner_sha256": fingerprint(Path(__file__)), "seed": seed, "epochs": args.epochs,
        "device": str(device), "score_batch_size": args.score_batch_size,
        "feature_batch_size": args.feature_batch_size,
        "settings": {name: list(flags) for name, flags in SETTINGS.items()},
    }
    output = args.output_dir
    config_path = output / "config.json"
    if args.resume:
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != setup:
            parser.error("Resume requires the same audited inputs, code and settings")
    else:
        output.mkdir(parents=True, exist_ok=False)
        config_path.write_text(json.dumps(setup, indent=2), encoding="utf-8")
    for file in (test_path, label_path):
        if fingerprint(file) != audit["data_sha256"][file.name]:
            raise ValueError(f"{file.name} differs from the audited test split")

    baseline_state = torch.load(baseline_checkpoint, map_location="cpu", weights_only=True)
    original_init = baseline_state["initial_state"]
    del baseline_state
    train, _ = load_matrix(train_path)
    fit = train[:audit["n_fit"]]
    mean = fit.mean(axis=0, dtype=np.float64)
    std = fit.std(axis=0, dtype=np.float64)
    active = std > 1e-4
    channels = int(active.sum())

    def normalize(data):
        return ((data[:, active] - mean[active]) / std[active]).astype(np.float32)

    weights = tuple(map(float, DataCharacteristicProfiler().profile_and_route(fit[:, active])["convex_weights"]))
    cfg = SIGNAL_PHYSICAL_CONFIGS["SWaT"].copy()
    fit = normalize(fit)
    usable = len(fit) // WINDOW * WINDOW
    if channels < 3 or usable < 4 * WINDOW:
        raise ValueError("Not enough active SWaT training channels or windows")
    windows = torch.from_numpy(fit[:usable].reshape(-1, WINDOW, channels).transpose(0, 2, 1).copy())
    del train, fit
    test, _ = load_matrix(test_path)
    test = normalize(test[:audit["n_scored"]])
    labels = (np.load(label_path, allow_pickle=False).reshape(-1)[:len(test)] > 0).astype(np.int32)
    if len(labels) != len(test) or np.unique(labels).size != 2:
        raise ValueError("Invalid SWaT test labels")

    all_rows, all_scores = {}, {}
    cache = {}
    init = None
    for arm in SETTINGS:
        print(f"SWaT seed {seed}: {arm}", flush=True)
        report = output / f"{arm}.json"
        scores_path = output / f"{arm}.npz"
        if args.resume and report.is_file() and scores_path.is_file():
            existing = json.loads(report.read_text(encoding="utf-8"))
            if init is not None and existing["initial_state"] != init:
                raise ValueError("The completed arm has different model initialization")
            init = existing["initial_state"]
            rows = existing["metrics"]
            with np.load(scores_path, allow_pickle=False) as archive:
                scores = {key: archive[key] for key in archive.files}
        else:
            model = build_matched(channels, device, seed, original_init)
            current_init = branch.initialization_digest(model)
            if init is not None and current_init != init:
                raise ValueError("Arms have different initialization")
            init = current_init
            positive, _, _, spatial = SETTINGS[arm]
            if not positive:
                model.dino_to_ts.requires_grad_(False)
            if not spatial:
                model.spatial_mae.requires_grad_(False)
            checkpoint = decoder_checkpoint if arm == "full" else output / f"{arm}.pt"
            if checkpoint.is_file():
                branch.restore_trained_weights(model, checkpoint, init)
            else:
                train_model(model, windows, channels, device, cfg, args, arm, cache)
                branch.save_trained_weights(model, checkpoint, init)
            streams = score_unmasked(model, test, device, args, cfg, arm, cache)
            scores = score_modes(arm, streams, weights, cfg)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            rows = read_metric_rows(scores, labels)
            if arm == "full":
                with np.load(args.decoder_run / "scores.npz", allow_pickle=False) as reference:
                    if not np.array_equal(reference["labels"], labels):
                        raise ValueError("The reference decoder evaluation used different test labels")
                    drift = max(float(np.max(np.abs(reference["contextual_decoder_unmasked"] - scores["full"]))),
                                0.0)
                print(f"  max score difference from saved full decoder: {drift:.3g}", flush=True)
            np.savez_compressed(scores_path, **scores)
            temporary = report.with_suffix(".tmp")
            temporary.write_text(json.dumps({"initial_state": init, "metrics": rows}, indent=2),
                                 encoding="utf-8")
            temporary.replace(report)
        all_rows.update({row["method"]: row for row in rows})
        all_scores.update(scores)
        branch.write_csv(output / "metrics.csv", list(all_rows.values()), list(rows[0]))
        write_deltas(output / "paired_deltas.csv", all_rows)
    save_events(output, labels, {name: all_scores[name] for name in SETTINGS})
    print(f"Saved results in {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
