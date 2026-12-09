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

---

## 🌟 Overview

**ViST-MAE** is a novel multivariate time-series anomaly detection framework designed to overcome the over-smoothing and interpolation shortcuts inherent in traditional autoencoders. Key components include:

- **Temporal Stream (`TimeMAE`)**: Suspicion-guided patch masking driven by discrete first- and second-order derivatives to suppress trivial temporal interpolation shortcuts.
- **Spatial Stream (`SpatialMAE`)**: Channel-wise topological consensus masking to capture inter-sensor physical correlations.
- **Vision Prior Flow (`DINOv2`)**: Transforms 1D series into high-dimensional 2D geometric manifolds via bilinear interpolation and channel replication, processed through a frozen `dinov2_vits14` extractor.
- **Minimax Adversarial Optimization**: Opposing symmetric KL updates train the visual projection and temporal branch. The resulting visual score provides complementary anomaly cues.
- **Continuous Profiler**: Closed-form autonomous convex routing $`(\gamma, \beta, \alpha)`$ derived from uncorrupted normal sequences without requiring anomaly labels.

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

Let $`X^{\mathrm{tr}}\in\mathbb{R}^{L\times C}`$ be the training matrix after channel filtering and replacement of missing values with zero. Write $`x_i=(X^{\mathrm{tr}}_{1,i},\ldots,X^{\mathrm{tr}}_{L,i})`$ for sensor $`i`$. We compute four statistics.

$$
\begin{aligned}
\rho_C &= \frac{2}{C(C-1)}\sum_{1\le i<j\le C}
             \left|\operatorname{corr}(x_i,x_j)\right|,\\
\rho_T &= \frac{1}{|\mathcal J|}\sum_{i\in\mathcal J}
             \left|\operatorname{corr}(x_{i,1:L-1},x_{i,2:L})\right|,
   & \mathcal J &= \{i:\operatorname{std}(x_i)>10^{-4}\},\\
d &= \frac{1}{C}\sum_{i=1}^{C}\mathbf{1}[n_i\le 15],
   & a &= \frac{1}{C}\sum_{i=1}^{C}\mathbf{1}[n_i\le 3].
\end{aligned}
$$

Here, $`\operatorname{corr}`$ is Pearson correlation and $`n_i`$ is the number of distinct training values for sensor $`i`$. Undefined correlations contribute zero. We set $`\rho_C=0`$ when $`C=1`$ and $`\rho_T=0.5`$ when $`\mathcal J`$ is empty.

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

With $`r_\Sigma=r_T+r_S+r_V`$, the fusion weights in Eq. (1) are

$$
(\alpha,\beta,\gamma)=
\begin{cases}
(r_T,r_S,r_V)/r_\Sigma & r_\Sigma>10^{-6},\\
(1,0,0) & \text{otherwise}.
\end{cases}
$$

The three weights sum to one and multiply the temporal, spatial, and visual scores, respectively. They are computed once from the training data.

#### Imaging and channel order

For a standardized window $`X\in\mathbb{R}^{T\times C}`$, sensor index is the row and time index is the column in the image. We first construct a single-channel map $`G`$ and then copy it to the three image channels.

$$
\begin{aligned}
G &= \operatorname{Resize}^{\mathrm{bilinear}}_{518\times518}
            \left(\tanh(X^\top/3)\right),\\
I_{h,w,k} &= G_{h,w},\qquad k\in\{1,2,3\}.
\end{aligned}
$$

Bilinear interpolation uses corner alignment disabled. The implementation returns tensors in batch–channel–height–width order.

Reordering the sensors preserves the time order of each signal while changing which sensors occupy neighboring rows. Thus the rendered input can retain within-sensor temporal structure, and its cross-channel patterns can change with the layout. When training and testing use the same layout, the trainable projector adapts to the features produced by the frozen DINOv2 backbone for that layout. This is a rationale for usefulness under consistent layouts. The tests below measure detection performance under one alternative fixed layout and under order changes introduced only at inference. On SMAP, we evaluated the same seed-43 checkpoint on 427,616 test points under three fixed test-time reorderings. Each ordering was applied to all three branches. The trained projection and fusion weights were kept fixed.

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

The reconstruction losses in Eq. (2) average squared error over the full window. In the legacy temporal decoder, masked patch positions are zero-filled before computing the loss. The spatial MSE uses all positions after restoration.

Let $`P`$ be the temporal reconstruction and $`Z`$ the projected DINOv2 feature sequence. For each batch item and sensor, define $`p=\operatorname{softmax}_t(\operatorname{clip}(P,-20,20))`$ and $`q=\operatorname{softmax}_t(\operatorname{clip}(Z,-20,20))`$. The softmax runs along the time axis. With $`\varepsilon=10^{-5}`$, the implementation uses

$$
D_\varepsilon(p,q)=\sum_{t=1}^{T}p_t
     \big[\log(p_t+\varepsilon)-\log(q_t+\varepsilon)\big].
$$

Let $`\mathcal D(P,Z)`$ be the mean of $`D_\varepsilon(p,q)+D_\varepsilon(q,p)`$ across the batch and sensors. For epoch $`e`$ starting at 1, set $`w_e=\min(1,e/3)`$ and $`g_e(x)=0.10\,\operatorname{clip}(w_e x,-10,10)`$. The KL terms in the two backward passes are

$$
\begin{aligned}
\mathcal L_{\mathrm{align}} &= g_e\big(\mathcal D(\operatorname{sg}(P),Z)\big),\\
\mathcal L_{\mathrm{adv}} &= g_e\big(-\mathcal D(P',\operatorname{sg}(Z))\big).
\end{aligned}
$$

Here, $`\operatorname{sg}`$ stops gradients and $`P'`$ is a second masked temporal forward pass. The first backward pass also includes the temporal and spatial reconstruction losses. Minimizing the first KL term brings the visual projection closer to the fixed temporal reconstruction. Minimizing the second pushes the temporal reconstruction away from the fixed visual projection. Before the optimizer step, the implementation clips the gradient norm to 5.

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

![Healthy-channel reconstruction error and paired effects for SMD and SMAP](docs/assets/ViST-MAE-seed43-crosstalk-paper.png)

On SMD, the full model has 24.86M parameters, including 2.81M trainable parameters and 22.06M frozen DINOv2 parameters. At batch size 4 on an RTX 4080 SUPER, median scoring latency was 4.145 ms per window with the visual scoring path and 1.696 ms per window with that path bypassed on the same checkpoint. The median paired overhead was 2.437 ms per window. This short-window measurement isolates the scoring-path cost. In the full SMD training run on an RTX 4090, the one-time training feature cache took 21.25 s.

### Reviewer 38D5

#### Residuals, calibration, and inference

At inference, both masks are disabled. Let $`u`$ index a length-224 window, $`t`$ denote the timestamp within that window, and $`b\in\{T,S\}`$ denote a reconstruction branch. For each $`t`$, sort the channel-wise squared residuals $`(\widehat X^b_{u,t,i}-X_{u,t,i})^2`$ in descending order as $`e^b_{u,t,(1)},\ldots,e^b_{u,t,(C)}`$. With $`\eta`$ the configured pooling coefficient,

$$
R^b_{u,t}=
\frac{\eta}{k_{\mathrm{core}}}\sum_{i=1}^{k_{\mathrm{core}}}e^b_{u,t,(i)}
+\frac{1-\eta}{k_{\mathrm{context}}}\sum_{i=1}^{k_{\mathrm{context}}}e^b_{u,t,(i)}.
$$

Both $`k`$ values are capped by the channel count. For the visual stream, $`p_{u,i,t}`$ and $`q_{u,i,t}`$ are the temporal and visual distributions defined above with masks disabled. The pointwise score sums forward KL contributions over sensors.

$$
R^V_{u,t}=\sum_{i=1}^{C}p_{u,i,t}
 \big[\log(p_{u,i,t}+\varepsilon)-\log(q_{u,i,t}+\varepsilon)\big].
$$

Let $`a_u`$ be the start of window $`u`$ and $`\mathcal W(n)=\{u:0\le n-a_u<224\}`$ the windows covering global timestamp $`n`$. Window starts are spaced by 16. For stream $`b\in\{T,S,V\}`$, let $`\bar R^b_{u,t}`$ denote its window score after the configured damping gate, if enabled. The aggregated score is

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

If $`\xi`$ is the configured rectification ratio, define $`h_\xi(z)=(1-\xi)z+\xi\max(z,0)`$. Before the final baseline shift, smoothing, and rescaling, the fused score is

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
