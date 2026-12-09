"""Paired SWaT experiment for contextual reconstruction of hidden time patches."""
import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.cuda.amp import autocast
from torch.nn import functional as F

import run_branch_ablation as branch
from run_swat_clean import (
    WINDOW, STRIDE, fingerprint, load_matrix, paths_for, range_vus, standard_best_f1,
)
from utils.config import SIGNAL_PHYSICAL_CONFIGS
from utils.profiler import DataCharacteristicProfiler


METRICS = ("VUS_ROC", "VUS_PR", "standard_Best_F1")
VIEWS = 4


class ContextualTemporalMAE(nn.Module):
    """Reuse the original temporal encoder and predict hidden patches from visible tokens."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        width = base.patch_embed.out_features
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder_norm = nn.LayerNorm(width)
        self.decoder_attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.decoder_mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(),
            nn.Linear(width * 2, width),
        )

    def predict(self, patches, kept):
        base = self.base
        positions = base.pos_embed[:, 1:]
        count, patch_count, _ = patches.shape
        kept_features = patches.gather(1, kept[..., None].expand(-1, -1, patches.shape[-1]))
        kept_positions = positions.expand(count, -1, -1).gather(
            1, kept[..., None].expand(-1, -1, positions.shape[-1]),
        )
        visible = base.patch_embed(kept_features) + kept_positions
        cls = (base.cls_token + base.pos_embed[:, :1]).expand(count, -1, -1)
        encoded = torch.cat((cls, visible), dim=1)
        for block in base.blocks:
            encoded = block(encoded)
        encoded = base.norm(encoded)[:, 1:]
        visible_idx = kept[..., None].expand(-1, -1, encoded.shape[-1])
        missing = torch.ones((count, patch_count), dtype=torch.bool, device=patches.device)
        missing.scatter_(1, kept, False)

        token_slots = self.mask_token.to(dtype=encoded.dtype).expand(count, patch_count, -1)
        token_slots = token_slots + positions.to(dtype=encoded.dtype)
        restored = token_slots.scatter(1, visible_idx, encoded)
        query = self.decoder_norm(restored)
        attended, _ = self.decoder_attention(query, query, query, need_weights=False)
        decoded = restored + attended
        decoded = decoded + self.decoder_mlp(decoded)
        # Preserve the original prediction head and its encoder-only visible path.
        output = base.decoder_pred(torch.where(missing[..., None], decoded, restored))
        return output, missing

    def forward(self, inputs, mask_ratio=0.75, is_training=True):
        if not is_training or mask_ratio <= 0:
            return self.base(inputs, mask_ratio=mask_ratio, is_training=is_training)

        base = self.base
        patches = base.sequence_to_patches(inputs)
        keep = max(1, int(base.num_patches * (1.0 - mask_ratio)))
        with torch.no_grad():
            view = patches.reshape(len(inputs), base.num_patches, base.ts_channels, base.patch_len)
            first = (view[..., 1:] - view[..., :-1]).abs()
            second = (first[..., 1:] - first[..., :-1]).abs()
            suspicion = first.sum(dim=(2, 3)) + 0.5 * second.sum(dim=(2, 3))
            kept = suspicion.argsort(dim=1)[:, :keep]
        predicted, _ = self.predict(patches, kept)
        # The original all-patch MSE now sends gradients through hidden predictions.
        loss = F.mse_loss(predicted.float(), patches.float())
        return base.patches_to_sequence(predicted), loss

    def out_of_context(self, inputs):
        """Average only predictions from views in which the target patch was hidden."""
        base = self.base
        patches = base.sequence_to_patches(inputs)
        positions = torch.arange(base.num_patches, device=inputs.device)
        if len(positions) < VIEWS:
            raise ValueError("Temporal model needs at least four patches for held-out views")
        total = torch.zeros_like(patches, dtype=torch.float32)
        count = torch.zeros_like(patches[..., :1], dtype=torch.float32)
        for group in positions.tensor_split(VIEWS):
            kept = group.expand(len(inputs), -1)
            predicted, missing = self.predict(patches, kept)
            missing = missing[..., None]
            total += predicted.float() * missing
            count += missing
        return base.patches_to_sequence(total / count)


@torch.inference_mode()
def score_both(model, test, device, args, cfg):
    if cfg["damping_scale"] != 0:
        raise ValueError("This runner implements the audited zero-damping SWaT configuration")
    model.eval()
    channels = test.shape[1]
    core = min(cfg["top_k_core"], channels)
    context = min(cfg["top_k_context"], channels)
    ratio = cfg["pooling_ratio"]
    values = torch.as_tensor(test, dtype=torch.float32, device=device)
    starts = np.arange(0, len(test) - WINDOW + 1, STRIDE)
    offsets = np.arange(WINDOW)
    length = int(starts[-1]) + WINDOW
    accum = np.zeros((4, length), dtype=np.float32)
    counts = np.zeros(length, dtype=np.float32)

    # The extra score replaces only the temporal residual. Visual KL and the
    # spatial residual are shared by both scoring modes on the new checkpoint.
    with autocast():
        for first in range(0, len(starts), args.score_batch_size):
            offsets_batch = starts[first:first + args.score_batch_size]
            batch = torch.stack([values[i:i + WINDOW].T for i in offsets_batch])
            unmasked, _ = model.temporal_mae(batch, mask_ratio=0.0, is_training=False)
            spatial, _, _ = model.spatial_mae(batch, mask_ratio=0.0, is_training=False)
            hidden = model.temporal_mae.out_of_context(batch)
            features = model.dinov2_extractor(model.project_to_dinov2_space(batch))
            visual = model.dino_to_ts(features).view(-1, channels, WINDOW)
            p = unmasked.float().clamp(-20, 20).softmax(dim=-1)
            q = visual.float().clamp(-20, 20).softmax(dim=-1)
            kl = (p * ((p + 1e-5).log() - (q + 1e-5).log())).sum(dim=1)
            pooled = [
                branch.residual_score(reconstruction, batch.float(), core, context, ratio)
                for reconstruction in (spatial, unmasked, hidden)
            ]
            idx = (offsets_batch[:, None] + offsets).ravel()
            for row, score in zip(accum, (kl, *pooled)):
                np.add.at(row, idx, score.float().cpu().numpy().ravel())
            np.add.at(counts, idx, 1.0)
            if (first // args.score_batch_size + 1) % 500 == 0:
                print(f"  scored {min(first+args.score_batch_size,len(starts)):,}/{len(starts):,} windows",
                      flush=True)
    visual, spatial, unmasked, hidden = accum / counts
    return (visual, spatial, unmasked), (visual, spatial, hidden)


def best_f1_prediction(score, labels):
    order = np.argsort(score)
    ordered = score[order]
    tp_prefix = np.r_[0, np.cumsum(labels[order], dtype=np.int64)]
    candidates = np.unique(np.r_[
        np.quantile(score, np.linspace(0.80, 0.999, 300)),
        np.linspace(score.min(), score.max(), 300),
    ])
    start = np.searchsorted(ordered, candidates, side="left")
    f1 = 2.0 * (tp_prefix[-1] - tp_prefix[start]) / (tp_prefix[-1] + len(labels) - start)
    threshold = candidates[int(f1.argmax())]
    return score >= threshold


def save_events(output, labels, variants):
    intervals = np.flatnonzero(np.diff(np.r_[False, labels.astype(bool), False]))
    predicted = {name: best_f1_prediction(score, labels) for name, score in variants.items()}
    rows = []
    for start, end in zip(intervals[::2], intervals[1::2]):
        row = {"start": int(start), "end_exclusive": int(end), "length": int(end-start)}
        for name, mask in predicted.items():
            count = int(mask[start:end].sum())
            row[f"{name}_correct_points"] = count
            row[f"{name}_coverage"] = count / (end - start)
        rows.append(row)
    branch.write_csv(output / "event_coverage.csv", rows, list(rows[0]))
    return {name: sum(row[f"{name}_correct_points"] > 0 for row in rows) for name in variants}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--baseline-run", required=True, type=Path)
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
    training_hash = fingerprint(train_path)
    if not audit["with_vistmae"] or training_hash != audit["data_sha256"][train_path.name]:
        raise ValueError("The audited baseline and the current training file must match")
    reference_checkpoint = args.baseline_run / "vistmae.pt"
    reference_scores = args.baseline_run / "scores.npz"
    reference_state = torch.load(reference_checkpoint, map_location="cpu", weights_only=True)
    baseline_init = reference_state["initial_state"]
    del reference_state
    seed = audit["seed"]
    args.epochs = audit["epochs"]
    args.feature_batch_size = audit.get("feature_batch_size", 4)
    if args.score_batch_size is None:
        args.score_batch_size = audit.get("score_batch_size", 4)
    if args.score_batch_size < 1:
        parser.error("--score-batch-size must be positive")
    setup = {
        "training_sha256": training_hash,
        "reference_checkpoint_sha256": fingerprint(reference_checkpoint),
        "reference_scores_sha256": fingerprint(reference_scores),
        "runner_sha256": fingerprint(Path(__file__)),
        "n_fit": audit["n_fit"], "n_scored": audit["n_scored"],
        "seed": seed, "epochs": args.epochs, "device": str(device),
        "feature_batch_size": args.feature_batch_size, "score_batch_size": args.score_batch_size,
        "train_mask_ratio": 0.75, "inference_views": VIEWS,
        "training_weights_source": "same random initialization as baseline; train from scratch",
    }
    output = args.output_dir
    config_path = output / "config.json"
    if args.resume:
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != setup:
            parser.error("--resume requires the same audited baseline, code and settings")
    else:
        output.mkdir(parents=True, exist_ok=False)
        config_path.write_text(json.dumps(setup, indent=2), encoding="utf-8")

    train, _ = load_matrix(train_path)
    fit = train[:setup["n_fit"]]
    mean = fit.mean(axis=0, dtype=np.float64)
    scale = fit.std(axis=0, dtype=np.float64)
    active = scale > 1e-4
    channels = int(active.sum())
    if channels < 3 or len(fit) < WINDOW * 4:
        raise ValueError("Need at least three active sensors and four training windows")

    def normalize(values):
        return ((values[:, active] - mean[active]) / scale[active]).astype(np.float32)

    train_normalized = normalize(fit)
    usable = len(train_normalized) // WINDOW * WINDOW
    windows = torch.from_numpy(
        train_normalized[:usable].reshape(-1, WINDOW, channels).transpose(0, 2, 1).copy(),
    )
    cfg = SIGNAL_PHYSICAL_CONFIGS["SWaT"].copy()
    weights = tuple(map(float, DataCharacteristicProfiler().profile_and_route(fit[:, active])["convex_weights"]))
    branch.seed_everything(seed)
    model = branch.build_model(channels, device, None)
    if branch.initialization_digest(model) != baseline_init:
        raise ValueError("Shared parameters no longer match the audited baseline initialization")
    # New decoder initialization must not change the original global masking RNG.
    with torch.random.fork_rng(devices=[]):
        model.temporal_mae = ContextualTemporalMAE(model.temporal_mae).to(device)
    init = branch.initialization_digest(model)
    checkpoint = output / "masked_decoder.pt"
    if checkpoint.is_file():
        branch.restore_trained_weights(model, checkpoint, init)
        print("Reusing the trained decoder checkpoint", flush=True)
    else:
        branch.train_model(model, windows, channels, device, cfg, args, "full", {})
        branch.save_trained_weights(model, checkpoint, init)
        print(f"Saved {checkpoint.resolve()}", flush=True)
    del windows, train_normalized, train, fit
    gc.collect()

    for file in (test_path, label_path):
        if fingerprint(file) != audit["data_sha256"][file.name]:
            raise ValueError(f"{file.name} differs from the audited baseline")
    test, _ = load_matrix(test_path)
    if len(test) != audit["n_test_raw"] or test.shape[1] != len(active):
        raise ValueError("Test dimensions differ from the audited SWaT run")
    test = normalize(test[:setup["n_scored"]])
    unmasked, held_out = score_both(model, test, device, args, cfg)
    scores = {
        "contextual_decoder_unmasked": branch.score_legacy_variant(unmasked, weights, cfg, smooth=True),
        "contextual_decoder_held_out": branch.score_legacy_variant(held_out, weights, cfg, smooth=True),
    }
    labels = (np.load(label_path, allow_pickle=False).reshape(-1) > 0).astype(np.int32)
    if len(labels) != audit["n_test_raw"]:
        raise ValueError("Test label length differs from the audited SWaT run")
    labels = labels[:len(test)]
    with np.load(reference_scores, allow_pickle=False) as saved:
        if not np.array_equal(labels, saved["labels"]):
            raise ValueError("Original and new test labels are misaligned")
        scores = {"legacy": saved["vistmae_legacy_fusion"], **scores}
    if np.unique(labels).size != 2:
        raise ValueError("Evaluation requires both label classes")
    for name, score in scores.items():
        if len(score) != len(labels) or not np.isfinite(score).all():
            raise ValueError(f"{name}: invalid scores")
    hits = save_events(output, labels, scores)
    records = []
    for name, score in scores.items():
        roc, pr = range_vus(score, labels, WINDOW)
        f1 = standard_best_f1(score, labels)
        records.append({"method": name, "VUS_ROC": roc, "VUS_PR": pr,
                        "standard_Best_F1": f1, "events_hit_at_Best_F1": hits[name]})
        print(f"{name}: VUS-ROC={roc:.5f} | VUS-PR={pr:.5f} | Best-F1={f1:.5f} | hits={hits[name]}",
              flush=True)
    branch.write_csv(output / "metrics.csv", records, list(records[0]))
    delta = [{"method": row["method"], **{key: row[key] - records[0][key] for key in METRICS}}
             for row in records[1:]]
    branch.write_csv(output / "paired_deltas.csv", delta, list(delta[0]))
    np.savez_compressed(output / "scores.npz", labels=labels, **scores)


if __name__ == "__main__":
    main()
