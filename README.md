# ViST-MAE: Decoupled Spatio-Temporal Masked Autoencoder with Vision Prior

Official PyTorch implementation of **"ViST-MAE: Decoupled Spatio-Temporal Masked Autoencoders with Vision Prior for Multivariate Time-Series Anomaly Detection"**.

## ICASSP 2027 supplementary material

- **Scoring.** We derive fusion weights from training-set statistics. At inference, both masks are disabled, scores from overlapping windows are averaged, and each active stream is calibrated using its unlabeled test scores.
- **Image input.** Sensors form the rows and time runs along the columns. After applying `tanh(X/3)`, we bilinearly resize the grayscale map to **518 × 518** and copy it to all three RGB channels. On SMAP, visual scoring was comparable when the same alternative sensor order was used in training and testing.
- **KL training.** We increase the KL weight over the first three epochs and limit the gradient magnitude. The SMAP ablation attributes most of the fused VUS-ROC gain to the visual score, which complements temporal and spatial reconstruction scores.
- **Evaluation.** Figure 3 reports VUS-ROC on the SMAP test split for models fitted on the training split. The follow-up ViST-MAE benchmark averages seeds **42, 43, 44, 45, and 46**. On SMD, all three metrics declined slightly with 10% block missingness and dropped more at 30%.

[Read the detailed responses below](#detailed-replies-to-reviewers) · [Open the standalone supplement](docs/ViST-MAE-ICASSP2027-detailed-response.md) · [Reproduce results or restore checkpoints](reproducibility/README.md)

---

## 🌟 Overview

**ViST-MAE** is a novel multivariate time-series anomaly detection framework designed to overcome the over-smoothing and interpolation shortcuts inherent in traditional autoencoders. Key components include:

- **Temporal Stream (`TimeMAE`)**: Suspicion-guided patch masking driven by discrete first- and second-order derivatives to suppress trivial temporal interpolation shortcuts.
- **Spatial Stream (`SpatialMAE`)**: Channel-wise topological consensus masking to capture inter-sensor physical correlations.
- **Vision Prior Flow (`DINOv2`)**: Transforms 1D series into high-dimensional 2D geometric manifolds via bilinear interpolation and channel replication, processed through a frozen `dinov2_vits14` extractor.
- **Minimax Adversarial Optimization**: Opposing symmetric KL updates train the visual projection and temporal branch. The resulting visual score provides complementary anomaly cues.
- **Continuous Profiler**: Closed-form autonomous convex routing $(\gamma, \beta, \alpha)$ derived from uncorrupted normal sequences without requiring anomaly labels.

---

## 🛠️ Environment Setup

```bash
# Clone the repository
git clone https://github.com/whl384/ViSTMAE.git
cd ViSTMAE

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- Python >= 3.9
- PyTorch >= 2.0.0
- torchvision
- timm >= 0.9.0
- numpy >= 1.22.0, < 2.0.0
- scikit-learn
- scipy
- pandas

---

## 📂 Data Preparation

Due to file size limits and standard benchmark licensing, datasets are not bundled directly within this repository. Please obtain the public benchmarks from their official open repositories and organize them inside the `dataset/` directory following this layout:

```text
ViSTMAE/
├── dataset/
│   ├── SMD/
│   │   ├── SMD_train.npy
│   │   ├── SMD_test.npy
│   │   └── SMD_test_label.npy
│   ├── SMAP/
│   │   ├── SMAP_train.npy
│   │   ├── SMAP_test.npy
│   │   └── SMAP_test_label.npy
│   ├── MSL/
│   │   ├── MSL_train.npy
│   │   ├── MSL_test.npy
│   │   └── MSL_test_label.npy
│   ├── SWaT/
│   │   ├── SWaT_train.npy
│   │   ├── SWaT_test.npy
│   │   └── SWaT_test_label.npy
│   └── PSM/
│       ├── PSM_train.npy
│       ├── PSM_test.npy
│       └── PSM_test_label.npy
```

> **Note on Data Sources**:
> - **SMD** (Server Machine Dataset): OmniAnomaly Benchmark Repository
> - **SMAP / MSL**: NASA Telemetry Data Repository
> - **SWaT**: iTrust Center for Research in Cyber Security
> - **PSM**: eBay Public Data Repository

---

## 🚀 Reproducibility & Benchmark Scripts

Run end-to-end training and evaluation across 5 random seeds (`42, 43, 44, 45, 46`). The evaluation pipeline outputs Mean ± Std for **Standard F1**, **VUS-ROC**, and **VUS-PR**:

```bash
# 1. Server Machine Dataset (SMD)
python run.py --dataset SMD --device cuda:0 --seeds 42 43 44 45 46

# 2. Soil Moisture Active Passive satellite (SMAP)
python run.py --dataset SMAP --device cuda:0 --seeds 42 43 44 45 46

# 3. Secure Water Treatment testbed (SWaT)
python run.py --dataset SWaT --device cuda:0 --seeds 42 43 44 45 46

# 4. Mars Science Laboratory rover (MSL)
python run.py --dataset MSL --device cuda:0 --seeds 42 43 44 45 46

# 5. Pooled Server Metrics (PSM)
python run.py --dataset PSM --device cuda:0 --seeds 42 43 44 45 46
```

---

## Detailed replies to reviewers

Thank you for assessing the paper. We will revise the implementation details in Sections 3.2–3.4 and narrow the claims about reconstruction shortcuts, cross-channel contamination, and benchmark performance. The submitted manuscript is the reference configuration below. Follow-up tuning and diagnostic experiments are identified where they inform the response.

### Reviewer 58F6

#### Adaptive fusion weights

The profiler operates on the retained channels of the training split. Let (c) be the mean absolute Pearson correlation across distinct channel pairs, with undefined correlations treated as zero. Let (t) be the mean absolute lag-one autocorrelation over channels whose training standard deviation exceeds 0.0001. If no channels qualify, (t=0.5). Let (d) and (a) be the fractions of channels with at most 15 and 3 distinct values, respectively. For a single channel, c = 0.

```text
c = [2 / (C × (C − 1))] × Σ_{i<j} |corr(X_i, X_j)|
t = (1 / |J|) × Σ_{i∈J} |corr(X_i[0:L−1], X_i[1:L])|
d = (1 / C) × Σ_i 1[unique_count(X_i) ≤ 15]
a = (1 / C) × Σ_i 1[unique_count(X_i) ≤ 3]
```

Here, `C` is the number of retained channels, `L` is the length of the training split, and `J` contains the channels that meet the standard-deviation cutoff.

The spatial response `r_S` is `(c − 0.25 + 0.10)(1 + 2a)` when `c ≥ 0.25`. Otherwise it is (0.12c/0.25) when there are at least 30 retained channels and `t ≥ 0.60`, and zero in the remaining case. The visual response `r_V` is `(d − 0.30 + 0.50) exp(−c/0.25)` when `c < 0.25` and `d ≥ 0.30`. Otherwise it is (0.70t) when `c < 0.25`, `t ≥ 0.60`, and there are at least 30 retained channels, and zero in the remaining case.

The temporal response `r_T` is (0.22t) when `c ≥ 0.25` and `a ≥ 0.20`, and (0.75t) when `c ≥ 0.25` and `a < 0.20`. For `c < 0.25`, it equals (t) when `t ≥ 0.60` and (0.50) otherwise. We divide each response by `r_T + r_S + r_V` to obtain (α, β, γ), with fallback (1, 0, 0) for a sum at most 0.000001. We will include the piecewise rules and their thresholds in Section 3.2.

#### Imaging and channel order

Each normalized time-by-channel window is transposed to channel-by-time order. We apply tanh with τ = 3, bilinearly resize the resulting scalar map to 518 × 518 with corner alignment disabled, and replicate it into three identical channels. Time runs along the horizontal axis and sensors along the vertical axis. Reordering the sensors preserves the time order of each signal while changing which sensors occupy neighboring rows. Thus the rendered input can retain within-sensor temporal structure, and its cross-channel patterns can change with the layout. When training and testing use the same layout, the trainable projector adapts to the features produced by the frozen DINOv2 backbone for that layout. This is a rationale for usefulness under consistent layouts. The tests below measure detection performance under one alternative fixed layout and under order changes introduced only at inference. On SMAP, we evaluated the same seed-43 checkpoint on 427,616 test points under three fixed test-time reorderings. Each ordering was applied to all three branches. The trained projection and fusion weights were kept fixed.

| Sensor order | Mean DINOv2 cosine | Visual-score Spearman | Visual VUS-ROC | Fused VUS-ROC | Fused VUS-PR | Fused Best-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1.0000 | 1.0000 | 0.5991 | 0.6178 | 0.1732 | 0.2801 |
| Reversed | 0.9692 | 0.6126 | 0.5611 | 0.4785 | 0.1268 | 0.2365 |
| Permutation 1 | 0.9235 | 0.5655 | 0.5653 | 0.5069 | 0.1381 | 0.2392 |
| Permutation 2 | 0.9434 | 0.4609 | 0.5525 | 0.4679 | 0.1258 | 0.2345 |

Encoder features remained broadly similar in cosine distance, while visual-score rankings and fused detection performance changed substantially. The visual-only score is the KL discrepancy against the temporal reconstruction, so its changes can reflect either representation. The measured drops support keeping sensor order consistent between training and deployment. A second experiment compared two SMAP models trained and evaluated with consistent channel layouts. We used training seed 43, 10 epochs, and one fixed alternative permutation (permutation seed 2026), applied to all three streams during both training and testing. Both models were evaluated on the same 427,616 labeled test timestamps.

| Train and test channel order | Score | VUS-ROC | VUS-PR | Standard Best-F1 |
|---|---|---:|---:|---:|
| Original | Visual KL | 0.59915 | 0.15853 | 0.25081 |
| Fixed alternative | Visual KL | 0.59617 | 0.15752 | 0.25026 |
| Original | Full fusion | 0.61802 | 0.17330 | 0.27953 |
| Fixed alternative | Full fusion | 0.61977 | 0.17727 | 0.28115 |

For this fixed alternative layout, visual KL scoring retained comparable performance and full-fusion performance improved slightly. The result is specific to one permutation and one training seed.

#### Reconstruction and opposing KL gradients

Equation (2) covers the full reconstruction window. In the legacy temporal decoder, the masked patch positions are zero-filled before the error is averaged over patches and channels. The spatial MSE likewise uses all positions after restoration. Equation (4) describes the opposing gradients. With the temporal reconstruction detached, the positive symmetric KL term trains the projection head to follow the temporal output. With the projected output detached, the negative term pushes the temporal branch away from that representation while reconstruction loss still constrains its output. Both nominal KL magnitudes are 0.10 in the submitted implementation, with a three-epoch ramp and clipping.

The motivation was to counter dependence on the same structure in the two representations. The divergence objective alone gives no guarantee about whether a particular anomaly is copied. In a PSM seed-42 control with the positive coefficient fixed at 0.025, adding negative KL of magnitude 0.10 increased the anomaly-specific visibility gain by 0.02017 (paired 95% interval 0.00894–0.03239) and the copy coefficient by 0.00988 (0.00744–0.01245). We will revise the shortcut-suppression claim accordingly. This is a follow-up diagnostic using the later PSM configuration.

#### Decoupling and computational cost

In a parameter-matched seed-43 experiment, we replaced the separate encoders with a shared encoder and evaluated on the unchanged benchmark test inputs.

| Dataset | Encoder | VUS-ROC | VUS-PR | Standard Best-F1 |
|---|---|---:|---:|---:|
| SMD | Shared | 0.85374 | 0.25253 | 0.29546 |
| SMD | Decoupled | 0.85850 | 0.25564 | 0.29688 |
| SMAP | Shared | 0.56392 | 0.15520 | 0.24766 |
| SMAP | Decoupled | 0.61783 | 0.17325 | 0.28012 |

In a separate single-channel perturbation test, the mean increase in reconstruction MSE on unperturbed channels fell from 0.01118 to 0.00726 on SMAP, a 35.0% reduction. The paired difference was (-0.00392) with a 95% interval of [−0.00551, −0.00185]. On SMD the reduction was 3.7%, and its interval included zero. This experiment supplies the direct decoupling comparison requested. The original point-masking ablation tests a change in masking granularity, which leaves the separate question of random versus gradient-guided patch selection open.

On SMD, the full model has 24.86M parameters, including 2.81M trainable parameters and 22.06M frozen DINOv2 parameters. At batch size 4 on an RTX 4080 SUPER, median scoring latency was 4.145 ms per window with the visual scoring path and 1.696 ms per window with that path bypassed on the same checkpoint. The median paired overhead was 2.437 ms per window. This short-window measurement isolates the scoring-path cost. In the full SMD training run on an RTX 4090, the one-time training feature cache took 21.25 s.

### Reviewer 38D5

#### Residuals, calibration, and inference

At inference, both masks are disabled. We score length-224 windows with stride 16 and average scores from all windows that cover each timestamp. Within a window we calculate squared residuals by channel and combine the mean of the largest `k_core` and `k_context` residuals using the configured pooling weight. The released implementation normalizes input channels using training means and standard deviations. Score calibration operates independently on each aggregated **unlabeled test-score stream** with positive fusion weight. The same dataset-level rule is applied to the temporal, spatial, and visual KL streams. For SMD, MSL, and PSM, the transformed score is `u = log1p(max(s, 0))`. For SMAP and SWaT, define `m = median(s)` and `MAD = median(abs(s - m))`. Then `u = sign(s - m) * log1p(abs(s - m) / (MAD + 1e-5))`. When `MAD < 1e-6`, use `u = s`. In all cases, standardize the transformed stream as `(u - mean(u)) / std(u)`, using 1 as the denominator when `std(u) < 1e-8`. These statistics are computed separately for each stream. The resulting calibrated scores are fused, smoothed, and rescaled.

We will also correct the discrepancy between Eqs. (3)–(4) and the released code. The training implementation applies softmax over time in each channel and averages the sum of the two KL directions across the batch and channels. At inference, it sums the forward KL contributions over channels to produce a timestamp score. Figure 1 will use `s_T`, `s_S`, and `s_KLD`, consistent with Eq. (1).

#### Baseline coverage and hyperparameter selection

The original baselines cover discrepancy-based models, temporal convolution, and generative reconstruction. This choice provides direct comparisons with methods using different anomaly scoring mechanisms and includes reconstruction-based approaches closely related to ViST-MAE. We added USD (Liu et al., ICASSP 2025), reproduced with a 400-epoch schedule at seed 42 and evaluated on the same data splits and metrics. On SWaT, USD reaches a higher Standard Best-F1 (0.7608 against 0.7519 for the updated ViST-MAE run). On the updated comparison, ViST-MAE has higher SWaT VUS-ROC and VUS-PR. We will identify USD’s single seed explicitly.

Figure 3 reports VUS-ROC on the SMAP test split for different patch lengths and training epochs. The models were fitted on the SMAP training split. The released training entry point fixes the epoch count at 10, and the legacy temporal model defaults to patch length 8. These curves describe sensitivity to patch length and training duration. We will specify the split used to compute them and document the model-selection procedure. The follow-up table with per-dataset KL coefficients used seed-42 test results to select those coefficients, then evaluated them at seeds 42–46 on the same splits. Those repetitions estimate initialization variability under the chosen configuration. They leave the question of performance under independent hyperparameter selection open.

#### MSL and interpretation of small ablations

The weaker MSL results are a limitation. In a seed-42 analysis of 34 matched events, 32 had median temporal residual at or below the 90th percentile of distant normal points. The mean event-local ROC-AUC for anomaly versus nearby-normal ranking was about 0.57 and stayed near that level after excluding 20 transition points on either side. The spatial score alone also showed weak local separation. A follow-up configuration improved from 0.6955 VUS-ROC with temporal scoring alone to 0.7402 after fusion on the same seed. TimesNet reaches 0.7880 VUS-ROC in the submitted table. The residual analysis suggests that weak temporal separation is a limiting factor. It does not identify the physical cause of individual anomalies.

We agree that small ablation differences should be interpreted with their effect sizes and evaluation settings. The parameter-matched encoder and fixed-checkpoint scoring controls are described above and below. The updated full-model row averages seeds 42–46. The matched encoder rows are seed 43. The separately reported both-KL-off row is seed 42. We will label the comparison setting of each row.

### Reviewer 25FE

#### Scope, hyperparameters, and robustness

ViST-MAE addresses multivariate time-series signal analysis, an ICASSP topic. The five benchmarks consist of sensor and telemetry sequences. We scope the findings to these data. Evaluation on speech-related signals is a direction for future work. We will expand the discussion of closely related ICASSP anomaly detection methods, including the USD comparison.

In the released implementation, the training mask ratios are 0.75 for temporal patches and 0.40 for channels, the temporal patch length defaults to 8, and both KL magnitudes are 0.10. These four settings are shared across the five datasets. The implementation has a separate spatial reconstruction multiplier, which is 1.1 on SWaT and 1.0 on the other four datasets. The profiler computes the score-fusion weights from the training split. We will state these settings separately from the patch-length sensitivity study and the later data-specific KL tuning.

Rendering may compress peaks or smooth fine details. Both reconstruction branches still process the standardized time series directly. To avoid abrupt updates early in training, we gradually increase the KL weight over the first three epochs and limit the gradient magnitude. We also clip the KL terms and retain the full-window reconstruction loss. Figure 3 shows the observed SMAP training trajectory under these settings.

The fixed seed-43 SMD checkpoint was evaluated with Gaussian noise added to standardized inputs and with 64-step block missingness followed by forward filling.

| SMD condition | VUS-ROC | VUS-PR | Standard Best-F1 |
|---|---:|---:|---:|
| Clean | 0.8585 | 0.2556 | 0.2969 |
| Gaussian noise, SD 0.5 | 0.8587 | 0.2576 | 0.2970 |
| Gaussian noise, SD 1.0 | 0.8579 | 0.2552 | 0.2921 |
| 10% block missingness | 0.8521 | 0.2496 | 0.2932 |
| 30% block missingness | 0.8307 | 0.2259 | 0.2719 |

Sensitivity varies across datasets. Under Gaussian noise with SD 1.0, SMAP VUS-ROC dropped from 0.6178 to 0.4989 in the corresponding seed-43 test. We will describe this as a dataset-specific robustness result.

### Reviewer 66FD

#### Contribution and adversarial ablation

Individual masked autoencoders, decoupling methods, and vision encoders have precedents. Our contribution combines time-patch and channel-token reconstruction with a separately calibrated visual discrepancy and training-statistics-based fusion for multivariate anomaly scoring. The matched shared-encoder experiment tests the contribution of separating the encoders under the same parameter count.

On SMAP at seed 42, the full KL run improved fused VUS-ROC by 0.04189 over both KL terms being disabled. Substituting only the visual score reproduced 0.04072 of that change. The full VUS-PR change was −0.00491. This supports a contribution to anomaly ranking through the visual score in that comparison. The matched PSM reconstruction probes described above give a direct test of the proposed shortcut mechanism and motivate the narrower claim.

### Reviewer 4B2A

#### Separating the visual score, the backbone, and the architecture

The original removal of the complete visual branch changes training and inference together. We separated these effects in follow-up controls. At seed 43, removing only the visual score at inference reduced VUS-ROC from 0.8585 to 0.8329 on SMD and from 0.6178 to 0.5031 on SMAP. A frozen random-backbone control yielded similar results on SMD and slightly higher scores on SMAP than the frozen pretrained backbone. The visual score contributes in these two comparisons. The backbone control leaves the incremental benefit of pretraining unestablished. Together with the matched encoder comparison and the KL-only controls, these results support a narrower account of the components’ contributions than wholesale branch removal alone.
