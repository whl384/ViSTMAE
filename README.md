# ViST-MAE: Decoupled Spatio-Temporal Masked Autoencoder with Vision Prior

Official PyTorch implementation of **"ViST-MAE: Decoupled Spatio-Temporal Masked Autoencoders with Vision Prior for Multivariate Time-Series Anomaly Detection"**.

## ICASSP 2027 supplementary material

- **Scoring.** We derive fusion weights from training-set statistics. At inference, both masks are disabled, scores from overlapping windows are averaged, and each active stream is calibrated using its unlabeled test scores.
- **Image input.** Sensors form the rows and time runs along the columns. After applying `tanh(X/3)`, we bilinearly resize the grayscale map to **518 × 518** and copy it to all three RGB channels. On SMAP, visual scoring was comparable when the same alternative sensor order was used in training and testing.
- **KL training.** We increase the KL weight over the first three epochs and limit the gradient magnitude. The SMAP ablation attributes most of the fused VUS-ROC gain to the visual score, which complements temporal and spatial reconstruction scores.
- **Evaluation.** Figure 3 reports VUS-ROC on the SMAP test split for models fitted on the training split. The follow-up ViST-MAE benchmark averages seeds **42, 43, 44, 45, and 46**. On SMD, all three metrics declined slightly with 10% block missingness and dropped more at 30%.

[Benchmark comparison (Word)](docs/assets/ViST-MAE-benchmark-comparison.docx) · [SMD and SMAP ablations (Excel)](docs/assets/ViST-MAE-SMD-SMAP-ablation.xlsx) · [Cross-channel interference figure (PDF)](docs/assets/ViST-MAE-seed43-crosstalk-paper.pdf)

The updated full-model benchmark reports the mean over five seeds (42–46). The ablation workbook labels the original Table 2 results and the individual follow-up settings, including the matched encoder comparison at seed 43. Inferred or unavailable values are flagged in the workbook.

[Read the detailed responses below](#detailed-replies-to-reviewers) · [Open the standalone supplement](docs/ViST-MAE-ICASSP2027-detailed-response.md) · [Reproduce results or restore checkpoints](reproducibility/README.md)

## Main benchmark results

**Updated ViST-MAE.** Mean ± sample standard deviation over five runs (seeds 42–46). Best-F1 is point-wise and VUS scores are range-aware.

| Dataset | Standard Best-F1 | VUS-ROC | VUS-PR |
|:--|--:|--:|--:|
| SMD | 0.3001 ± 0.0022 | 0.8594 ± 0.0015 | 0.2585 ± 0.0025 |
| MSL | 0.2493 ± 0.0041 | 0.7296 ± 0.0078 | 0.2285 ± 0.0081 |
| SMAP | 0.2777 ± 0.0029 | 0.6148 ± 0.0067 | 0.1739 ± 0.0039 |
| SWaT | 0.7519 ± 0.0010 | 0.7129 ± 0.0050 | 0.4839 ± 0.0040 |
| PSM | 0.6048 ± 0.0054 | 0.7347 ± 0.0010 | 0.5198 ± 0.0012 |

<details>
<summary>Full comparison with the nine baselines</summary>

#### SMD

| Method | Best-F1 | VUS-ROC | VUS-PR |
|:--|--:|--:|--:|
| TimesNet | 0.2110 | 0.8420 | 0.2040 |
| AT | 0.0798 | 0.5117 | 0.0796 |
| DCdetector | 0.0805 | 0.5145 | 0.0814 |
| ICDiffAD | 0.2368 | 0.7378 | 0.1447 |
| ModernTCN | 0.1967 | 0.7707 | 0.1596 |
| D3R | 0.2037 | 0.7139 | 0.1445 |
| ATF-UAD | 0.0949 | 0.4310 | 0.0497 |
| DiffAD | 0.1432 | 0.5840 | 0.0719 |
| USD (ICASSP 2025) | 0.1626 | 0.6494 | 0.1290 |
| ViST-MAE (ours, updated) | 0.3001 ± 0.0022 | 0.8594 ± 0.0015 | 0.2585 ± 0.0025 |

#### MSL

| Method | Best-F1 | VUS-ROC | VUS-PR |
|:--|--:|--:|--:|
| TimesNet | 0.2318 | 0.7880 | 0.2731 |
| AT | 0.1907 | 0.3890 | 0.1041 |
| DCdetector | 0.0280 | 0.3900 | 0.0948 |
| ICDiffAD | 0.3317 | 0.7584 | 0.3114 |
| ModernTCN | 0.2496 | 0.7747 | 0.3010 |
| D3R | 0.1977 | 0.6492 | 0.2057 |
| ATF-UAD | 0.2133 | 0.6163 | 0.1906 |
| DiffAD | 0.1906 | 0.6025 | 0.1879 |
| USD (ICASSP 2025) | 0.1906 | 0.6198 | 0.1985 |
| ViST-MAE (ours, updated) | 0.2493 ± 0.0041 | 0.7296 ± 0.0078 | 0.2285 ± 0.0081 |

#### SMAP

| Method | Best-F1 | VUS-ROC | VUS-PR |
|:--|--:|--:|--:|
| TimesNet | 0.2422 | 0.5495 | 0.1352 |
| AT | 0.2268 | 0.4571 | 0.1239 |
| DCdetector | 0.0940 | 0.4444 | 0.1149 |
| ICDiffAD | 0.2801 | 0.5823 | 0.1555 |
| ModernTCN | 0.2413 | 0.5470 | 0.1395 |
| D3R | 0.2297 | 0.4897 | 0.1345 |
| ATF-UAD | 0.2268 | 0.4344 | 0.1159 |
| DiffAD | 0.2268 | 0.5680 | 0.1545 |
| USD (ICASSP 2025) | 0.2268 | 0.3825 | 0.1222 |
| ViST-MAE (ours, updated) | 0.2777 ± 0.0029 | 0.6148 ± 0.0067 | 0.1739 ± 0.0039 |

#### SWaT

| Method | Best-F1 | VUS-ROC | VUS-PR |
|:--|--:|--:|--:|
| TimesNet | 0.2165 | 0.2974 | 0.1158 |
| AT | 0.2146 | 0.5561 | 0.2679 |
| DCdetector | 0.4079 | 0.5191 | 0.1495 |
| ICDiffAD | 0.7734 | 0.6226 | 0.4253 |
| ModernTCN | 0.2165 | 0.2735 | 0.0941 |
| D3R | 0.2374 | 0.5922 | 0.1708 |
| ATF-UAD | 0.4268 | 0.5435 | 0.2058 |
| DiffAD | 0.2165 | 0.2645 | 0.0921 |
| USD (ICASSP 2025) | 0.7608 | 0.6152 | 0.4072 |
| ViST-MAE (ours, updated) | 0.7519 ± 0.0010 | 0.7129 ± 0.0050 | 0.4839 ± 0.0040 |

#### PSM

| Method | Best-F1 | VUS-ROC | VUS-PR |
|:--|--:|--:|--:|
| TimesNet | 0.4343 | 0.6344 | 0.4373 |
| AT | 0.4342 | 0.5486 | 0.3309 |
| DCdetector | 0.4001 | 0.5235 | 0.3366 |
| ICDiffAD | 0.5687 | 0.6465 | 0.4160 |
| ModernTCN | 0.4345 | 0.6480 | 0.4668 |
| D3R | 0.4350 | 0.5750 | 0.3701 |
| ATF-UAD | 0.4577 | 0.4603 | 0.3318 |
| DiffAD | 0.4348 | 0.5102 | 0.3201 |
| USD (ICASSP 2025) | 0.4345 | 0.6091 | 0.4274 |
| ViST-MAE (ours, updated) | 0.6048 ± 0.0054 | 0.7347 ± 0.0010 | 0.5198 ± 0.0012 |

</details>

The eight earlier baselines are the five-seed averages reported in the submitted table. USD (ICASSP 2025) is a separate 400-epoch reproduction at seed 42 using the same benchmark splits and metrics. The updated ViST-MAE KL settings were selected using seed-42 test results and held fixed for seeds 43–46.

[Download the Word comparison table](docs/assets/ViST-MAE-benchmark-comparison.docx) · [View per-seed ViST-MAE results](reproducibility/per_seed.csv)

---

## 🌟 Overview

**ViST-MAE** is a novel multivariate time-series anomaly detection framework designed to overcome the over-smoothing and interpolation shortcuts inherent in traditional autoencoders. Key components include:

- **Temporal Stream (`TimeMAE`)**: Suspicion-guided patch masking driven by discrete first- and second-order derivatives to suppress trivial temporal interpolation shortcuts.
- **Spatial Stream (`SpatialMAE`)**: Channel-wise topological consensus masking to capture inter-sensor physical correlations.
- **Vision Prior Flow (`DINOv2`)**: Transforms 1D series into high-dimensional 2D geometric manifolds via bilinear interpolation and channel replication, processed through a frozen `dinov2_vits14` extractor.
- **Minimax Adversarial Optimization**: Opposing symmetric KL updates train the visual projection and temporal branch. The resulting visual score provides complementary anomaly cues.
- **Continuous Profiler**: Closed-form autonomous convex routing `(γ, β, α)` derived from uncorrupted normal sequences without requiring anomaly labels.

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


### Run the updated model

`run.py` defaults to the model and scoring settings used for the updated benchmark. It uses the original decoder with the KL settings and fusion rules recorded for each dataset. The original submission settings are available with `--preset original`.

```bash
XFORMERS_DISABLED=1 python run.py --dataset SMD --device cuda:0 \
  --seeds 42 43 44 45 46 --output-dir results/follow-up-smd
```

Use a new output directory for a fresh run. To resume, use the same command with `--resume`. If `--output-dir` is omitted, the updated runner writes to `results/follow-up-<dataset>`. Use `--data-root` to point to another dataset directory. Invalid training arrays fail before model fitting. See the [reproducibility notes](reproducibility/README.md) for how these settings were selected.

---

## Detailed replies to reviewers

Thank you for assessing the paper. We will revise the implementation details in Sections 3.2–3.4 and narrow the claims about reconstruction shortcuts, cross-channel contamination, and benchmark performance. The submitted manuscript is the reference configuration below. Follow-up tuning and diagnostic experiments are identified where they inform the response.

### Reviewer 58F6

#### Adaptive fusion weights

Let X be the filtered training matrix, with L time steps and C sensor channels. Missing values are set to zero before profiling. The vector xᵢ contains the training readings for sensor i. We compute four statistics.

$$
\begin{aligned}
\rho_C &= \frac{2}{C(C-1)}\sum_{1\le i<j\le C}
             \left|\mathrm{corr}(x_i,x_j)\right|,\\
\rho_T &= \frac{1}{|\mathcal J|}\sum_{i\in\mathcal J}
             \left|\mathrm{corr}(x_{i,1:L-1},x_{i,2:L})\right|,
   & \mathcal J &= \{i:\mathrm{std}(x_i)>10^{-4}\},\\
d &= \frac{1}{C}\sum_{i=1}^{C}\mathbf{1}[n_i\le 15],
   & a &= \frac{1}{C}\sum_{i=1}^{C}\mathbf{1}[n_i\le 3].
\end{aligned}
$$

Here, corr is Pearson correlation, J is the set of channels above the standard-deviation threshold, and nᵢ is the number of distinct training values for sensor i. Undefined correlations contribute zero. A single channel gives a cross-channel correlation of zero. An empty J gives a temporal statistic of 0.5.

The profiler maps these statistics to temporal, spatial, and visual responses. Within each piecewise rule, the first matching case applies.

$$
r_T =
\begin{cases}
0.22\rho_T & \rho_C\ge 0.25,\ a\ge 0.20,\\
0.75\rho_T & \rho_C\ge 0.25,\ a<0.20,\\
\rho_T & \rho_C<0.25,\ \rho_T\ge 0.60,\\
0.50 & \text{otherwise}.
\end{cases}
$$

$$
r_S =
\begin{cases}
(\rho_C-0.25+0.10)(1+2a) & \rho_C\ge 0.25,\\
0.12\rho_C/0.25 & \rho_C<0.25,\ C\ge 30,\ \rho_T\ge 0.60,\\
0 & \text{otherwise}.
\end{cases}
$$

$$
r_V =
\begin{cases}
(d-0.30+0.50)\exp(-\rho_C/0.25) & \rho_C<0.25,\ d\ge 0.30,\\
0.70\rho_T & \rho_C<0.25,\ C\ge 30,\ \rho_T\ge 0.60,\\
0 & \text{otherwise}.
\end{cases}
$$

Let the total response be the sum of the temporal, spatial, and visual responses. The fusion weights in Eq. (1) are

$$
(\alpha,\beta,\gamma)=
\begin{cases}
(r_T,r_S,r_V)/r_\Sigma & r_\Sigma>10^{-6},\\
(1,0,0) & \text{otherwise}.
\end{cases}
$$

The three weights sum to one and multiply the temporal, spatial, and visual scores, respectively. They are computed once from the training data.

#### Imaging and channel order

For a standardized time-by-sensor window X, the image places sensors in rows and time in columns. We resize a single-channel map G and copy it to all three image channels.

$$
\begin{aligned}
G &= \mathrm{Resize}^{\mathrm{bilinear}}_{518\times518}
            \left(\tanh(X^\top/3)\right),\\
I_{h,w,k} &= G_{h,w},\qquad k\in\{1,2,3\}.
\end{aligned}
$$

Bilinear interpolation uses corner alignment disabled. The implementation returns tensors in batch–channel–height–width order.

Reordering sensors changes which rows are adjacent in the image while preserving each sensor's time order. A fixed layout gives the trainable projection head a consistent arrangement of frozen DINOv2 features.

**Training and testing with the same channel order.** We trained one SMAP model in the original order and another in one fixed alternative order. Each model used its training order in all three streams at test time. Both runs used seed 43 and 10 epochs, and both were evaluated on the same 427,616 test timestamps.

| Score and metric | Original order | Fixed alternative |
|:--|--:|--:|
| Visual KL · VUS-ROC | 0.59915 | 0.59617 |
| Visual KL · VUS-PR | 0.15853 | 0.15752 |
| Visual KL · Best-F1 | 0.25081 | 0.25026 |
| Full fusion · VUS-ROC | 0.61802 | 0.61977 |
| Full fusion · VUS-PR | 0.17330 | 0.17727 |
| Full fusion · Best-F1 | 0.27953 | 0.28115 |

Visual KL performance was comparable across these two fixed layouts. The three full-fusion metrics were slightly higher under the tested alternative layout.

<details>
<summary>Additional check: changing channel order only at test time</summary>

In this separate check, we kept the original-order SMAP seed-43 checkpoint, projection head, and fusion weights fixed. We changed only the test inputs, applying each ordering to all three streams. The resulting performance drops show the sensitivity of this checkpoint to a change in the input layout after training.

| Test order | Visual VUS-ROC | Fused VUS-ROC |
|:--|--:|--:|
| Original | 0.5991 | 0.6178 |
| Reversed | 0.5611 | 0.4785 |
| Permutation 1 | 0.5653 | 0.5069 |
| Permutation 2 | 0.5525 | 0.4679 |

| Test order | Fused VUS-PR | Fused Best-F1 |
|:--|--:|--:|
| Original | 0.1732 | 0.2801 |
| Reversed | 0.1268 | 0.2365 |
| Permutation 1 | 0.1381 | 0.2392 |
| Permutation 2 | 0.1258 | 0.2345 |

| Test order | DINOv2 cosine similarity | Visual-score rank correlation |
|:--|--:|--:|
| Original | 1.0000 | 1.0000 |
| Reversed | 0.9692 | 0.6126 |
| Permutation 1 | 0.9235 | 0.5655 |
| Permutation 2 | 0.9434 | 0.4609 |

The cosine similarity compares frozen features with the original order. Rank correlation is Spearman correlation between visual KL scores under the two orders.

</details>

#### Reconstruction and opposing KL gradients

The reconstruction losses in Eq. (2) average squared error over the full window. In the legacy temporal decoder, masked patch positions are zero-filled before computing the loss. The spatial MSE uses all positions after restoration.

Let P be the temporal reconstruction and Z the projected DINOv2 sequence. For each sample and sensor, we clip the two sequences to the range −20 to 20 and apply softmax over time to obtain p and q. The expression below uses ε = 10⁻⁵.

$$
D_\varepsilon(p,q)=\sum_{t=1}^{T}p_t
     \big[\log(p_t+\varepsilon)-\log(q_t+\varepsilon)\big].
$$

The symmetric discrepancy is the sum of both KL directions, averaged over samples and sensors. At epoch e, starting at one, the warm-up factor is the smaller of 1 and e/3. The function gₑ multiplies its input by this factor, clips to the interval −10 to 10, then multiplies by 0.10.

The two KL terms used for training are

$$
\begin{aligned}
\mathcal L_{\mathrm{align}} &= g_e\big(\mathcal D(\mathrm{sg}(P),Z)\big),\\
\mathcal L_{\mathrm{adv}} &= g_e\big(-\mathcal D(P',\mathrm{sg}(Z))\big).
\end{aligned}
$$

Here, sg stops gradients and P′ is a second masked temporal forward pass. The first backward pass also includes both reconstruction losses. The first KL term aligns the visual projection to the fixed temporal output. The second pushes the temporal output away from the fixed visual projection. The implementation clips the gradient norm to 5 before the optimizer step.

The motivation was to counter dependence on the same structure in the two representations. The divergence objective alone gives no guarantee about whether a particular anomaly is copied. In a PSM seed-42 control with the positive coefficient fixed at 0.025, adding negative KL of magnitude 0.10 increased the anomaly-specific visibility gain by 0.02017 (paired 95% interval 0.00894–0.03239) and the copy coefficient by 0.00988 (0.00744–0.01245). We will revise the shortcut-suppression claim accordingly. This is a follow-up diagnostic using the later PSM configuration.

#### Decoupling and computational cost

**Detection on the original test data.** We compared the decoupled encoders with a parameter-matched shared encoder on the same unperturbed SMD and SMAP test splits (seed 43).

| Dataset | Encoder | VUS-ROC | VUS-PR | Standard Best-F1 |
|---|---|---:|---:|---:|
| SMD | Shared | 0.85374 | 0.25253 | 0.29546 |
| SMD | Decoupled | 0.85850 | 0.25564 | 0.29688 |
| SMAP | Shared | 0.56392 | 0.15520 | 0.24766 |
| SMAP | Decoupled | 0.61783 | 0.17325 | 0.28012 |

All three detection metrics improved with decoupling in this comparison. The largest VUS-ROC gain was on SMAP, from **0.56392 to 0.61783**.

**Cross-channel interference.** We perturbed one sensor at a time and measured the increase in reconstruction MSE on the sensors left untouched. On SMAP, this extra error fell from 0.01118 to 0.00726 with decoupling (**35.0% lower**). The paired difference was −0.00392 with a 95% interval of [−0.00551, −0.00185]. SMD showed a 3.7% reduction, with an interval that included zero. These intervals describe the perturbation test at seed 43.

![Healthy-channel reconstruction error and paired effects for SMD and SMAP](docs/assets/ViST-MAE-seed43-crosstalk-paper.png)

**Computational cost on SMD.** The full model has 24.86M parameters, including 2.81M trainable parameters and 22.06M frozen DINOv2 parameters. At batch size 4 on an RTX 4080 SUPER, median scoring latency was 4.145 ms per window with the visual scoring path and 1.696 ms per window with that path bypassed on the same checkpoint. The median paired overhead was 2.437 ms per window. This short-window measurement isolates the scoring-path cost. In the full SMD training run on an RTX 4090, the one-time training feature cache took 21.25 s.

### Reviewer 38D5

#### Residuals, calibration, and inference

At inference, both masks are disabled. Index the windows by u and their time offsets by t. For each reconstruction branch b and window offset, sort the channel-wise squared residuals from largest to smallest. The symbol η is the configured pooling coefficient.

$$
R^b_{u,t}=
\frac{\eta}{k_{\mathrm{core}}}\sum_{i=1}^{k_{\mathrm{core}}}e^b_{u,t,(i)}
+\frac{1-\eta}{k_{\mathrm{context}}}\sum_{i=1}^{k_{\mathrm{context}}}e^b_{u,t,(i)}.
$$

Both pooling counts are capped at the number of sensors. In the visual stream, p and q are the temporal and visual distributions with the masks disabled. The score sums forward KL contributions across sensors at each time offset.

$$
R^V_{u,t}=\sum_{i=1}^{C}p_{u,i,t}
 \big[\log(p_{u,i,t}+\varepsilon)-\log(q_{u,i,t}+\varepsilon)\big].
$$

Window starts are spaced by 16, and aᵤ is the start of window u. At each timestamp n, W(n) contains every window whose 224 time steps cover n. The window score includes the configured damping gate when enabled.

$$
s_b(n)=\frac{1}{|\mathcal W(n)|}
       \sum_{u\in\mathcal W(n)} \bar R^b_{u,n-a_u}.
$$

Each active stream is calibrated independently using its unlabeled test-score sequence. All streams use the same calibration settings within each run. At timestamp n, a configured logarithmic transform compresses the raw score, and the resulting sequence is standardized.

$$
z_n=g(s_n),\qquad
\widetilde{s}(n)=\frac{z_n-\mu_z}{\sigma_*}.
$$

In the standard transform, the score is clipped below at zero before applying `log1p`. When robust centering is enabled, the score is first centered by its median and scaled by MAD, then transformed using a signed logarithm. With near-zero MAD, the raw scores go directly to standardization. The exact transform and numerical thresholds are in [the calibration implementation](utils/postprocess.py).

The mean and standard deviation are computed over the transformed sequence for that stream. A nearly constant sequence uses a fixed denominator of one.

$$
\sigma_*=
\begin{cases}
\sigma_z & \sigma_z\ge 10^{-8},\\
1 & \text{otherwise}.
\end{cases}
$$

The configured rectification ratio ξ blends the standardized reconstruction score with its positive part. Before the final baseline shift, smoothing, and rescaling, the fused score is

$$
s_{\mathrm{fused}}=\alpha\,h_\xi(\widetilde s_T)+
                   \beta\,h_\xi(\widetilde s_S)+
                   \gamma\,\widetilde s_V.
$$

Input standardization is a separate step that uses training-set means and standard deviations. Figure 1 will use the same score notation as Eq. (1).

#### Baseline coverage and hyperparameter selection

The original baselines cover discrepancy-based models, temporal convolution, and generative reconstruction. This choice provides direct comparisons with methods using different anomaly scoring mechanisms and includes reconstruction-based approaches closely related to ViST-MAE. We added USD (Liu et al., ICASSP 2025), reproduced with a 400-epoch schedule at seed 42 and evaluated on the same data splits and metrics. On SWaT, USD reaches a higher Standard Best-F1 (0.7608 against 0.7519 for the updated ViST-MAE run). On the updated comparison, ViST-MAE has higher SWaT VUS-ROC and VUS-PR. We will identify USD’s single seed explicitly.

Figure 3 reports VUS-ROC on the SMAP test split for different patch lengths and training epochs. The models were fitted on the SMAP training split. The released training entry point fixes the epoch count at 10, and the legacy temporal model defaults to patch length 8. These curves describe sensitivity to patch length and training duration. We will specify the split used to compute them and document the model-selection procedure. The follow-up table with per-dataset KL coefficients used seed-42 test results to select those coefficients, then evaluated them at seeds 42–46 on the same splits. Those repetitions estimate initialization variability under the chosen configuration. They leave the question of performance under independent hyperparameter selection open.

#### MSL and interpretation of small ablations

On MSL, the temporal residual analysis showed overlap between anomalous and nearby normal windows. The follow-up configuration improved VUS-ROC from 0.6955 with temporal scoring alone to 0.7402 after fusion on the same seed. This provides a concrete example of the value of combining the score streams.

The updated full-model row averages five seeds (42–46). The parameter-matched encoder rows use seed 43 and the both-KL-off control uses seed 42. The supplementary workbook reports the setting for each result.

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


### Reviewer 66FD

#### Contribution and adversarial ablation

Individual masked autoencoders, decoupling methods, and vision encoders have precedents. Our contribution combines time-patch and channel-token reconstruction with a separately calibrated visual discrepancy and training-statistics-based fusion for multivariate anomaly scoring. The matched shared-encoder experiment tests the contribution of separating the encoders under the same parameter count.

On SMAP at seed 42, the full KL run improved fused VUS-ROC by 0.04189 over both KL terms being disabled. Substituting only the visual score reproduced 0.04072 of that change. The full VUS-PR change was −0.00491. This supports a contribution to anomaly ranking through the visual score in that comparison. The matched PSM reconstruction probes described above give a direct test of the proposed shortcut mechanism and motivate the narrower claim.

### Reviewer 4B2A

#### Component ablation summary on SMAP and SMD

The tables below summarize the supplied module-removal results. The full model is the final mean over five seeds (42–46). The vision-prior row comes from the submitted Table 2. The workbook gives the reporting settings for each comparison. The KL-off and earlier shared-encoder results are recorded at seed 42.

**SMAP**

| Configuration | VUS-ROC | VUS-PR | Standard Best-F1 |
|:--|--:|--:|--:|
| **Full ViST-MAE** | 0.6148 | 0.1739 | 0.2777 |
| Without spatial topology | 0.555 | 0.160 | 0.252 |
| Without temporal dynamics | 0.548 | 0.157 | 0.243 |
| Without vision prior | 0.4979 | 0.1315 | 0.2323 |
| Without KL | 0.562 | 0.172 | 0.249 |
| Shared encoder | 0.542 | 0.147 | 0.251 |

**SMD**

| Configuration | VUS-ROC | VUS-PR | Standard Best-F1 |
|:--|--:|--:|--:|
| **Full ViST-MAE** | 0.8594 | 0.2585 | 0.3001 |
| Without spatial topology | 0.847 | 0.245 | 0.291† |
| Without temporal dynamics | 0.844 | 0.233 | — |
| Without vision prior | 0.8202 | 0.2103 | 0.2480 |
| Without KL | 0.856 | 0.253 | 0.299 |
| Shared encoder | 0.852 | 0.251 | 0.296 |

On SMAP, the full-model row is higher on all three metrics than each listed variant. These differences summarize the results as reported. The matched encoder and checkpoint controls below provide the paired comparisons.

† The SMD Best-F1 value of 0.291 is supplied with an inferred column assignment. The dash marks an unavailable result. [Download the ablation workbook](docs/assets/ViST-MAE-SMD-SMAP-ablation.xlsx).

#### Separating the visual score, the backbone, and the architecture

The original removal of the complete visual branch changes training and inference together. We separated these effects in follow-up controls. At seed 43, removing only the visual score at inference reduced VUS-ROC from 0.8585 to 0.8329 on SMD and from 0.6178 to 0.5031 on SMAP. A frozen random-backbone control yielded similar results on SMD and slightly higher scores on SMAP than the frozen pretrained backbone. The visual score contributes in these two comparisons. The backbone control leaves the incremental benefit of pretraining unestablished. Together with the matched encoder comparison and the KL-only controls, these results support a narrower account of the components’ contributions than wholesale branch removal alone.
