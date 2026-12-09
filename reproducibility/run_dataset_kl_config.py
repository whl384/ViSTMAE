import os
import csv
import hashlib
import json
import time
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
# (time-branch KL sign, train visual projector with positive KL)
ARM_SETTINGS = {
    "negative": (-1, True),
    "negative_weak": (-1, True),
    "off": (0, True),
    "projector_off": (-1, False),
    "both_off": (0, False),
    "positive": (1, True),
}
COMPARISONS = (
    ("negative_weak", "off"),
    ("negative_weak", "both_off"),
    ("negative_weak", "negative"),
    ("negative", "off"),                 # temporal negative KL: trained projector
    ("negative", "projector_off"),       # projector positive KL: negative KL on
    ("off", "both_off"),                  # projector positive KL: negative KL off
    ("projector_off", "both_off"),         # temporal negative KL: fixed projector
    ("negative", "both_off"),             # full objective vs neither KL term
    ("positive", "off"),
    ("negative", "positive"),
)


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


PROBE_FIELDS = [
    "start", "channel", "offset", "length", "signed_amplitude",
    "copy_coefficient", "clean_rmse", "rmse_to_clean_target",
]


def make_probe_design(test, labels, seed, limit):
    # Test labels are used exclusively to select normal windows for this
    # diagnostic. They do not affect training, scoring, or model selection.
    y = np.asarray(labels).reshape(-1) > 0
    cumulative = np.concatenate(([0], np.cumsum(y, dtype=np.int64)))
    starts = np.arange(0, len(test) - WINDOW_SIZE + 1, WINDOW_SIZE)
    starts = starts[cumulative[starts + WINDOW_SIZE] == cumulative[starts]]
    if not len(starts):
        raise ValueError("The synthetic probe requires a fully normal test window.")
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.choice(starts, min(limit, len(starts)), replace=False))
    channels = rng.integers(0, test.shape[1], size=len(starts))
    offsets = rng.integers(WINDOW_SIZE // 4, WINDOW_SIZE // 2, size=len(starts))
    signs = rng.choice([-1, 1], size=len(starts))
    return [(int(t), int(c), int(i), length, float(sign * amplitude))
            for t, c, i, sign in zip(starts, channels, offsets, signs)
            for length in (1, 16) for amplitude in (2, 4)]


def probe_reconstruction(model, test, design, device, folder, arm, batch_size):
    """Measure the response of the unmasked temporal decoder to a known perturbation."""
    model.eval()
    rows = []
    traces = {key: [] for key in ("clean_input", "injected_input", "clean_reconstruction",
                                  "injected_reconstruction")}
    with torch.no_grad(), autocast():
        for j in range(0, len(design), batch_size):
            cases = design[j:j + batch_size]
            clean = torch.from_numpy(np.stack([
                test[t:t + WINDOW_SIZE].T for t, _, _, _, _ in cases
            ])).to(device=device, dtype=torch.float32)
            injected = clean.clone()
            for b, (_, c, i, length, a) in enumerate(cases):
                injected[b, c, i:i + length] += a
            clean_hat, _ = model.temporal_mae(clean, mask_ratio=0.0, is_training=False)
            injected_hat, _ = model.temporal_mae(injected, mask_ratio=0.0, is_training=False)
            clean, injected, clean_hat, injected_hat = (
                x.float().cpu().numpy() for x in (clean, injected, clean_hat, injected_hat)
            )
            for b, (t, c, i, length, a) in enumerate(cases):
                sl = slice(i, i + length)
                clean_error = clean_hat[b, c, sl] - clean[b, c, sl]
                corrupted_error = injected_hat[b, c, sl] - clean[b, c, sl]
                response = injected_hat[b, c, sl] - clean_hat[b, c, sl]
                delta = injected[b, c, sl] - clean[b, c, sl]
                rows.append(dict(zip(PROBE_FIELDS, (
                    t, c, i, length, a, float(np.dot(response, delta) / np.dot(delta, delta)),
                    float(np.sqrt(np.mean(clean_error ** 2))),
                    float(np.sqrt(np.mean(corrupted_error ** 2))),
                ))))
                for key, x in zip(traces, (clean, injected, clean_hat, injected_hat)):
                    traces[key].append(x[b, c, :])
    if not all(np.isfinite(row[key]) for row in rows for key in PROBE_FIELDS[5:]):
        raise ValueError(f"{arm}: nonfinite probe results")
    write_csv(folder / f"{arm}_reconstruction_probe.csv", rows, PROBE_FIELDS)
    np.savez_compressed(folder / f"{arm}_reconstruction_probe.npz",
                        design=np.asarray(design), **{k: np.asarray(v) for k, v in traces.items()})
    return rows


def paired_interval(starts, differences, seed):
    # Resample occupied 1,792-timestamp blocks, keeping paired windows together.
    _, blocks = np.unique(starts // (8 * WINDOW_SIZE), return_inverse=True)
    counts = np.bincount(blocks)
    if len(counts) < 2:
        return None, None, len(counts)
    totals = np.bincount(blocks, weights=differences)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(counts), size=(2000, len(counts)))
    means = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return float(lo), float(hi), len(counts)


def summarize_probe(dataset, seed, probe_results):
    summaries = []
    for candidate, baseline in COMPARISONS:
        name = f"{candidate}_minus_{baseline}"
        if baseline not in probe_results or candidate not in probe_results:
            continue
        ref = probe_results[baseline]
        treatment = probe_results[candidate]
        before_ids = [tuple(row[k] for k in PROBE_FIELDS[:5]) for row in ref]
        after_ids = [tuple(row[k] for k in PROBE_FIELDS[:5]) for row in treatment]
        if before_ids != after_ids:
            raise ValueError("Perturbation windows differ across checkpoint pairs")
        for length in (1, 16):
            for amplitude in (2, 4):
                pairs = [(before, after) for before, after in zip(ref, treatment)
                         if before["length"] == length and abs(before["signed_amplitude"]) == amplitude]
                starts = np.asarray([before["start"] for before, _ in pairs])
                for metric in PROBE_FIELDS[5:]:
                    x = np.asarray([before[metric] for before, _ in pairs])
                    y = np.asarray([after[metric] for _, after in pairs])
                    diff = y - x
                    lo, hi, blocks = paired_interval(starts, diff, seed)
                    summaries.append({
                        "dataset": dataset, "seed": seed, "contrast": name,
                        "length": length, "amplitude": amplitude, "metric": metric,
                        "n_windows": len(diff), "n_blocks": blocks,
                        "baseline_mean": float(x.mean()), "candidate_mean": float(y.mean()),
                        "mean_delta": float(diff.mean()), "ci95_low": lo, "ci95_high": hi,
                    })
    return summaries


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


def train_model(ultimate_net, all_data_tensor, CHANNELS, device, cfg, args,
                kl_sign, projector_kl, feature_cache, temporal_kl_weight, projector_kl_weight):
    BATCH_SIZE, ACCUM_STEPS = 4, 8

    train_loader = [
        all_data_tensor[b * BATCH_SIZE: (b + 1) * BATCH_SIZE]
        for b in range(len(all_data_tensor) // BATCH_SIZE)
    ]

    opt_spatial_dino = torch.optim.AdamW([
        {"params": ultimate_net.spatial_mae.parameters()},
        {"params": ultimate_net.dino_to_ts.parameters()},
    ], lr=4e-4, weight_decay=0.04)
    opt_temporal = torch.optim.AdamW(ultimate_net.temporal_mae.parameters(), lr=4e-4, weight_decay=0.03)

    if "train" not in feature_cache:
        print(f"  caching DINOv2 training features (batch {args.feature_batch_size})", flush=True)
        started = time.perf_counter()
        used_windows = len(train_loader) * BATCH_SIZE
        feature_cache["train"] = cache_training_features(
            ultimate_net, all_data_tensor[:used_windows], device, args.feature_batch_size,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        print(f"  training feature cache ready in {time.perf_counter() - started:.1f}s", flush=True)
    else:
        print("  reusing DINOv2 training features", flush=True)
    cached_train_dino_feats = feature_cache["train"]

    epochs = args.epochs
    sched_spatial = torch.optim.lr_scheduler.CosineAnnealingLR(opt_spatial_dino, T_max=args.schedule_epochs, eta_min=1e-6)
    sched_temporal = torch.optim.lr_scheduler.CosineAnnealingLR(opt_temporal, T_max=args.schedule_epochs, eta_min=1e-6)
    scaler = GradScaler()

    for epoch in range(epochs):
        ultimate_net.train()
        train_indices = list(range(len(train_loader)))
        random.shuffle(train_indices)
        opt_spatial_dino.zero_grad()
        opt_temporal.zero_grad()
        adv_warmup = min(1.0, (epoch + 1) / 3.0)

        for step, m_idx in enumerate(train_indices):
            x_batch = train_loader[m_idx].to(device, non_blocking=True)
            start_b, end_b = m_idx * BATCH_SIZE, (m_idx + 1) * BATCH_SIZE

            with autocast():
                P_out, loss_t = ultimate_net.temporal_mae(x_batch, mask_ratio=0.75, is_training=True)
                s_purified, loss_s, _ = ultimate_net.spatial_mae(x_batch, mask_ratio=0.40, is_training=True)
                dino_feats = cached_train_dino_feats[start_b:end_b].to(device, non_blocking=True)
                mapped = ultimate_net.dino_to_ts(dino_feats)
                Z_dino = mapped.view(mapped.shape[0], CHANNELS, WINDOW_SIZE)

                if projector_kl:
                    raw_contrast = ultimate_net.compute_symmetric_kld(P_out.detach(), Z_dino, 1.0) * adv_warmup
                    projector_loss = torch.clamp(raw_contrast, -10.0, 10.0) * projector_kl_weight
                else:
                    projector_loss = 0.0
                loss_phase1 = (projector_loss + cfg["spatial_loss_weight"] * loss_s + loss_t) / ACCUM_STEPS
            scaler.scale(loss_phase1).backward()

            with autocast():
                P_out_adv, _ = ultimate_net.temporal_mae(x_batch, mask_ratio=0.75, is_training=True)
                raw_adv = kl_sign * ultimate_net.compute_symmetric_kld(P_out_adv, Z_dino.detach(), 1.0) * adv_warmup
                loss_adv = torch.clamp(raw_adv, -10.0, 10.0) * temporal_kl_weight / ACCUM_STEPS
            if kl_sign:
                scaler.scale(loss_adv).backward()

            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(opt_spatial_dino)
                scaler.unscale_(opt_temporal)
                torch.nn.utils.clip_grad_norm_(ultimate_net.parameters(), max_norm=5.0)
                scaler.step(opt_spatial_dino)
                scaler.step(opt_temporal)
                scaler.update()
                opt_spatial_dino.zero_grad()
                opt_temporal.zero_grad()

        sched_spatial.step()
        sched_temporal.step()
        print(f"  epoch {epoch + 1}/{epochs} complete", flush=True)

    print("  training complete", flush=True)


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


def run_trial(base_seed, all_data_tensor, test_data, true_labels_raw, CHANNELS,
              device, cfg, args, kl_sign, projector_kl, expected_init, probe_design, folder, arm, feature_cache, temporal_kl_weight, projector_kl_weight):
    seed_everything(base_seed)
    ultimate_net = build_model(CHANNELS, device, args.pretrained_weights)
    initial_state = initialization_digest(ultimate_net)
    if expected_init is not None and initial_state != expected_init:
        raise RuntimeError("Trainable initialization differs across paired arms")

    projector = ultimate_net.dino_to_ts
    projector_initial = {k: t.detach().cpu().clone() for k, t in projector.state_dict().items()}
    if not projector_kl:
        projector.requires_grad_(False)

    checkpoint_path = folder / f"{arm}.pt"
    if checkpoint_path.is_file():
        restore_trained_weights(ultimate_net, checkpoint_path, initial_state)
        print(f"  loaded {checkpoint_path.name}; resuming at scoring", flush=True)
    else:
        train_model(ultimate_net, all_data_tensor, CHANNELS, device, cfg, args,
                    kl_sign, projector_kl, feature_cache, temporal_kl_weight, projector_kl_weight)
        save_trained_weights(ultimate_net, checkpoint_path, initial_state)
        print(f"  saved {checkpoint_path.name} before evaluation", flush=True)
    if not projector_kl and any(not torch.equal(t.detach().cpu(), projector_initial[k])
                                for k, t in projector.state_dict().items()):
        raise RuntimeError(f"{arm}: fixed projector weights changed")
    probe_rows = probe_reconstruction(
        ultimate_net, test_data, probe_design, device, folder, arm, args.score_batch_size,
    )
    total_len = len(test_data)
    global_kld = np.zeros(total_len, dtype=np.float32)
    global_spatial = np.zeros(total_len, dtype=np.float32)
    global_temporal = np.zeros(total_len, dtype=np.float32)
    global_counts = np.zeros(total_len, dtype=np.float32)
    ungated = np.zeros((3, total_len), dtype=np.float32)

    ultimate_net.eval()
    k_core = min(cfg["top_k_core"], CHANNELS)
    k_context = min(cfg["top_k_context"], CHANNELS)
    alpha_pool = cfg["pooling_ratio"]

    test_tensor = torch.tensor(test_data, dtype=torch.float32).to(device)
    start_indices = list(range(0, total_len - WINDOW_SIZE + 1, STRIDE))

    test_cache = feature_cache.setdefault("test", [])
    populate_test_cache = not test_cache
    print("  scoring test windows with " + ("new" if populate_test_cache else "cached")
          + " DINOv2 features", flush=True)
    with torch.no_grad(), autocast():
        for b_start in range(0, len(start_indices), args.score_batch_size):
            b_starts = start_indices[b_start: b_start + args.score_batch_size]
            seg_batch = torch.stack([test_tensor[s:s + WINDOW_SIZE].T for s in b_starts])

            P_pure, _ = ultimate_net.temporal_mae(seg_batch, mask_ratio=0.0, is_training=False)
            S_pure, _, _ = ultimate_net.spatial_mae(seg_batch, mask_ratio=0.0, is_training=False)

            top_vals_sp = torch.topk((S_pure - seg_batch) ** 2, k=k_context, dim=1)[0]
            l2_spatial = (alpha_pool * top_vals_sp[:, :k_core].mean(dim=1) + (1.0 - alpha_pool) * top_vals_sp.mean(dim=1)).cpu().numpy()

            top_vals_tp = torch.topk((P_pure - seg_batch) ** 2, k=k_context, dim=1)[0]
            l2_temporal = (alpha_pool * top_vals_tp[:, :k_core].mean(dim=1) + (1.0 - alpha_pool) * top_vals_tp.mean(dim=1)).cpu().numpy()

            dino_feats_raw = test_features_for_batch(
                ultimate_net, seg_batch, b_start // args.score_batch_size,
                test_cache, populate_test_cache,
            )
            mapped = ultimate_net.dino_to_ts(dino_feats_raw)
            Z_dino_raw = mapped.view(mapped.shape[0], CHANNELS, WINDOW_SIZE)
            p_p = torch.softmax(torch.clamp(P_pure.float(), -20.0, 20.0), dim=-1)
            f_p = torch.softmax(torch.clamp(Z_dino_raw.float(), -20.0, 20.0), dim=-1)
            kld_matrix = p_p * (torch.log(p_p + 1e-5) - torch.log(f_p + 1e-5))
            kld_score = torch.sum(kld_matrix, dim=-2).cpu().numpy()
            idx_mat = (np.array(b_starts)[:, None] + np.arange(WINDOW_SIZE)).ravel()
            for storage, branch in zip(ungated, (kld_score, l2_spatial, l2_temporal)):
                np.add.at(storage, idx_mat, branch.ravel())
            damping = cfg["damping_scale"]
            if damping > 0.0:
                seg_diff = torch.abs(seg_batch[:, :, 1:] - seg_batch[:, :, :-1])
                gate_m = torch.max(F.pad(seg_diff, (1, 0), mode='replicate'), dim=1)[0]
                w_gate = (1.0 / (1.0 + damping * gate_m)).cpu().numpy()
                kld_score *= w_gate
                l2_spatial *= w_gate
                l2_temporal *= w_gate

            np.add.at(global_kld, idx_mat, kld_score.ravel())
            np.add.at(global_spatial, idx_mat, l2_spatial.ravel())
            np.add.at(global_temporal, idx_mat, l2_temporal.ravel())
            np.add.at(global_counts, idx_mat, 1.0)

    max_idx = ((total_len - WINDOW_SIZE) // STRIDE) * STRIDE + WINDOW_SIZE
    counts = np.maximum(global_counts[:max_idx], 1e-8)
    gated = tuple(x[:max_idx] / counts for x in (global_kld, global_spatial, global_temporal))
    raw = ungated[:, :max_idx] / counts
    labels = (np.asarray(true_labels_raw).reshape(-1)[:max_idx] > 0).astype(np.int32)
    return gated, raw, labels, initial_state, probe_rows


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




def evaluate_scores(gated, raw, labels, cfg, profiler_weights, args, percentile_coefficients=None):
    modes = {"legacy_fusion": profiler_weights}
    if args.branch_diagnostics:
        modes.update(
            temporal_only=(0.0, 0.0, 1.0),
            spatial_only=(0.0, 1.0, 0.0),
            visual_only=(1.0, 0.0, 0.0),
        )
    scores = {name: score_legacy_variant(gated, weights, cfg, smooth=True)
              for name, weights in modes.items()}
    if args.branch_diagnostics:
        scores["temporal_residual_raw"] = raw[2]
    if percentile_coefficients is not None:
        from rescore_msl_percentile import branch_percentile

        bias, penalty = percentile_coefficients
        visual = branch_percentile(raw[0], cfg)
        temporal = branch_percentile(raw[2], cfg, rectify=True)
        scores["percentile_fusion"] = (
            np.maximum(visual, temporal + bias) - penalty * np.minimum(visual, temporal)
        )
    metrics = {}
    for name, score in scores.items():
        if not np.isfinite(score).all():
            raise ValueError(f"{name}: nonfinite scores")
        print(f"  evaluating {name}", flush=True)
        metrics[name] = ranking_metrics(score, labels, WINDOW_SIZE, skip_vus=args.skip_vus)
    return scores, metrics, modes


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


def dataset_coefficients(parser, entries, datasets, count, option):
    coefficients = {}
    for entry in entries:
        dataset, separator, encoded = entry.partition("=")
        if not separator or dataset not in datasets or dataset in coefficients:
            parser.error(f"{option}: expected a unique selected dataset in {entry!r}")
        try:
            values = [float(value) for value in encoded.split(",")]
        except ValueError:
            parser.error(f"{option}: expected numeric values in {entry!r}")
        if len(values) != count or not np.isfinite(values).all():
            parser.error(f"{option}: expected {count} finite value(s) in {entry!r}")
        if count == 1 and values[0] <= 0:
            parser.error(f"{option}: use a positive weight or disable KL through the arm")
        if count == 2 and values[1] < 0:
            parser.error(f"{option}: the percentile penalty must be nonnegative")
        coefficients[dataset] = values[0] if count == 1 else values
    return coefficients


def main():
    parser = argparse.ArgumentParser(description="Ablate the two KL updates in ViST-MAE independently.")
    parser.add_argument("--datasets", nargs="+", choices=("SMAP", "SMD", "MSL", "PSM"), default=["SMAP", "SMD"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--arms", nargs="+", choices=tuple(ARM_SETTINGS),
                        default=["negative", "off", "projector_off", "both_off"])
    parser.add_argument("--data-root", type=Path, default=Path(PROJECT_DIR))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse completed training checkpoints in this output directory.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--weak-negative-kl-weight", type=float, default=0.025,
                        help="Temporal KL coefficient for negative_weak. Original negative uses 0.1.")
    parser.add_argument("--positive-kl-by-dataset", nargs="+", default=[], metavar="DATASET=WEIGHT")
    parser.add_argument("--negative-kl-by-dataset", nargs="+", default=[], metavar="DATASET=WEIGHT",
                        help="Overrides the negative_weak arm for the selected dataset.")
    parser.add_argument("--percentile-by-dataset", nargs="+", default=[], metavar="DATASET=BIAS,PENALTY",
                        help="Also evaluate percentile fusion on the selected dataset.")
    parser.add_argument("--schedule-epochs", type=int,
                        help="Cosine schedule length. Defaults to the number of training epochs.")
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--feature-batch-size", type=int, default=16,
                        help="Batch size for frozen training features, shared across arms.")
    parser.add_argument("--branch-diagnostics", action="store_true",
                        help="Also score each branch alone without changing the profiler weights.")
    parser.add_argument("--pretrained-weights", type=Path, help="Optional local DINOv2 ViT-S/14 weights")
    parser.add_argument("--skip-vus", action="store_true", help="Skip range and VUS metrics for smoke runs")
    parser.add_argument("--probe-windows", type=int, default=256)
    args = parser.parse_args()
    for name, count in (("positive_kl_by_dataset", 1), ("negative_kl_by_dataset", 1),
                        ("percentile_by_dataset", 2)):
        entries = getattr(args, name)
        setattr(args, name, dataset_coefficients(parser, entries, args.datasets, count,
                                                "--" + name.replace("_", "-")))
    if not 0 < args.weak_negative_kl_weight < 0.1:
        parser.error("--weak-negative-kl-weight must be strictly between 0 and 0.1")
    if args.schedule_epochs is None:
        args.schedule_epochs = args.epochs
    if args.schedule_epochs < args.epochs:
        parser.error("--schedule-epochs must be at least --epochs")
    if min(args.epochs, args.score_batch_size, args.feature_batch_size) < 1:
        parser.error("Epochs and batch sizes must be positive.")
    if any(len(set(values)) != len(values) for values in (args.datasets, args.seeds, args.arms)):
        parser.error("Datasets, seeds, and arms must be unique.")
    if args.pretrained_weights is not None:
        args.pretrained_weights = args.pretrained_weights.expanduser().resolve()
        if not args.pretrained_weights.is_file():
            parser.error("The pretrained weights file does not exist.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a small smoke test.")

    if args.probe_windows < 1:
        parser.error("--probe-windows must be positive")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key != "resume"}
    config.update(torch_version=str(torch.__version__), window=WINDOW_SIZE, stride=STRIDE)
    config_path = args.output_dir / "config.json"
    if args.resume:
        if not config_path.is_file():
            parser.error("--resume requires an existing output directory with config.json.")
        old_config = json.loads(config_path.read_text(encoding="utf-8"))
        for key in ("positive_kl_by_dataset", "negative_kl_by_dataset", "percentile_by_dataset"):
            old_config.setdefault(key, {})
        changes = sorted(key for key in old_config.keys() | config.keys()
                         if key not in {"score_batch_size", "output_dir", "arms"}
                         and old_config.get(key) != config.get(key))
        if not set(old_config.get("arms", ())).issubset(args.arms):
            changes.append("arms (existing arms must be retained)")
        if changes:
            parser.error("Resume settings differ: " + ", ".join(changes))
        if not any(args.output_dir.glob("*/seed*/*.pt")):
            parser.error("This directory contains no trained checkpoints. Start a new output directory.")
        if old_config.get("arms") != args.arms:
            old_config["arms"] = list(args.arms)
            temp_config = config_path.with_suffix(".tmp")
            temp_config.write_text(json.dumps(old_config, indent=2), encoding="utf-8")
            temp_config.replace(config_path)
    else:
        if args.output_dir.exists():
            parser.error(f"{args.output_dir} exists. Choose a new --output-dir to keep that run.")
        args.output_dir.mkdir(parents=True, exist_ok=False)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    metrics_names = list(ranking_metrics(np.arange(2), np.arange(2), skip_vus=True))
    rows, deltas, probe_summaries = [], [], []
    for dataset in args.datasets:
        train, test, labels, windows, channels = load_dataset(dataset, args.data_root)
        profile = DataCharacteristicProfiler().profile_and_route(train)
        weights = tuple(map(float, profile["convex_weights"]))
        cfg = SIGNAL_PHYSICAL_CONFIGS[dataset].copy()
        for seed in args.seeds:
            folder = args.output_dir / dataset / f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=args.resume)
            results, probe_results = {}, {}
            design = make_probe_design(test, labels, seed, args.probe_windows)
            initial_state = None
            feature_cache = {}
            for name in args.arms:
                kl_sign, projector_kl = ARM_SETTINGS[name]
                temporal_kl_weight = 0.1 if kl_sign else 0.0
                if name == "negative_weak":
                    temporal_kl_weight = args.negative_kl_by_dataset.get(dataset, args.weak_negative_kl_weight)
                projector_kl_weight = args.positive_kl_by_dataset.get(dataset, 0.1) if projector_kl else 0.0
                percentile_coefficients = args.percentile_by_dataset.get(dataset)
                print(f"{dataset} seed {seed}: {name} (temporal KL={kl_sign}, "
                      f"projector KL={'on' if projector_kl else 'off'}, weight={temporal_kl_weight})", flush=True)
                gated, raw, covered, initial_state, probe_rows = run_trial(
                    seed, windows, test, labels, channels, device, cfg,
                    args, kl_sign, projector_kl, initial_state, design, folder, name, feature_cache,
                    temporal_kl_weight, projector_kl_weight,
                )
                if np.unique(covered).size != 2:
                    raise ValueError(f"{dataset}: covered test data require both classes")
                scores, metrics, modes = evaluate_scores(
                    gated, raw, covered, cfg, weights, args, percentile_coefficients,
                )
                np.savez_compressed(
                    folder / f"{name}.npz", labels=covered, index=np.arange(len(covered)),
                    raw_visual=raw[0], raw_spatial=raw[1], raw_temporal=raw[2], **scores,
                )
                report = {
                    "metrics": metrics, "score_weights": modes, "scoring_config": cfg,
                    "trainable_init_sha256": initial_state,
                    "n_train": len(train), "n_test": len(test), "n_scored": len(covered),
                    "channels": channels, "backbone": "pretrained_frozen", "temporal_kl_sign": kl_sign,
                    "projector_kl": projector_kl,
                    "temporal_kl_weight": temporal_kl_weight,
                    "projector_kl_weight": projector_kl_weight,
                    "percentile_coefficients": percentile_coefficients,
                    "score_batch_size": args.score_batch_size,
                }
                (folder / f"{name}.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False), encoding="utf-8",
                )
                results[name] = metrics
                probe_results[name] = probe_rows
                rows.extend({"dataset": dataset, "seed": seed, "arm": name, "score": score, **values}
                            for score, values in metrics.items())
                write_csv(args.output_dir / "per_seed.csv", rows,
                          ["dataset", "seed", "arm", "score", *metrics_names])

            probe_summaries.extend(summarize_probe(dataset, seed, probe_results))
            if probe_summaries:
                write_csv(args.output_dir / "paired_reconstruction_probe.csv", probe_summaries,
                          list(probe_summaries[0]))

            for candidate, baseline in COMPARISONS:
                if candidate not in results or baseline not in results:
                    continue
                for score, values in results[candidate].items():
                    other = results[baseline][score]
                    diff = {key: value - other[key] if value is not None and other[key] is not None else None
                            for key, value in values.items()}
                    deltas.append({"dataset": dataset, "seed": seed, "contrast": f"{candidate}_minus_{baseline}",
                                   "score": score, **diff})
            if deltas:
                write_csv(args.output_dir / "paired_deltas.csv", deltas,
                          ["dataset", "seed", "contrast", "score", *metrics_names])
    print(f"Saved scores and paired comparisons in {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
