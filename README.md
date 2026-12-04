# Project 1: Energy-Aware Prediction in Wireless Sensor Networks

An empirical, dataset-based simulation study investigating prediction-triggered transmission for Wireless Sensor Networks (WSNs) using real indoor temperature measurements from the **Intel Berkeley Research Lab**.

## 1. Research Question & Literature Context

> **Research Question:** *How much can prediction-based transmission reduce communication while keeping temperature reconstruction error within a chosen limit?*

This project is motivated by **Dr. Rajeev Kumar et al. (2020)**, *"An Adaptive Prediction Strategy with Clustering in Wireless Sensor Network"* (APSCT), *International Journal of Wireless Information Networks*, 27(4), 575–587 ([Springer](https://link.springer.com/article/10.1007/s10776-020-00496-2)). Based on the paper's published abstract and metadata summary, APSCT combines sensor clustering with grey prediction and exploits spatial and temporal correlations to study the tradeoff between prediction accuracy and communication/computation energy on Intel Berkeley Research Lab data.

*(Scope note: Only the published abstract and summary metadata were consulted rather than the paywalled full article text, so this project makes no claim about what APSCT leaves open or exact proprietary equations. Instead, it implements a focused multi-mote causal dual-prediction benchmark—covering independent per-mote baselines, adaptive thresholding, rolling GM(1,1), spatial correlation analysis, and cluster-based prediction (`cluster_representative` and `cluster_hybrid`)—to quantify the communication–accuracy–compute tradeoff transparently.)*

---

## 2. Dataset & Data Quality Audit

- **Source:** Intel Berkeley Research Lab (`data.txt` inside `data/raw/data.zip`, plus sensor coordinates in `data/raw/mote_locs.txt`). Note: at download time, `http://db.csail.mit.edu/labdata/data.txt.gz` returned `502 Bad Gateway`, so the identical dataset was retrieved from an archive mirror (`linsea423/Intel_Lab_Data`).
- **Raw Dataset Audit (`2,313,682` rows, Feb 28 – Apr 5, 2004):**
  - Unsorted row order across motes and timestamps.
  - `526` rows with missing `moteid` / `temperature`, `899` missing `humidity`, `903` missing `light`, `93,879` missing `voltage`.
  - `10,392` rows with missing or invalid `moteid` outside `1..54` (including `55–58`, `6485`, `33117`, `65407`).
  - Late-March battery-voltage drops cause severe thermistor saturation faults (`-38.4 °C`, `122.153 °C`, up to `385.568 °C`).
- **Experiment Subset & Cleaning:**
  - **Variable:** `temperature` (°C), **8 spatially distributed motes:** `3, 22, 41, 44, 47, 48, 49, 51`.
  - **Clean Study Window:** `2004-02-28` through `2004-03-21` (23 continuous days prior to battery-collapse faults).
  - **Cleaning:** `341,960` rows in window → `1` physical outlier (`< 10 °C`) dropped, `0` duplicates/NaNs → **`341,959` clean rows**.
  - **Sampling Cadence:** Median interval `32.0 s` (95th percentile `92.6 s`, max gap `88,748.7 s` during lab outages). Missing epochs/gaps are **not** interpolated or forward-filled so that synthetic constant readings do not artificially inflate transmission reduction.
- **Chronological Train/Test Split (Strict Temporal Separation):**
  - **Tuning Split:** `2004-02-28` to `2004-03-10` (`190,026` readings) — used solely for spatial clustering, adaptive volatility scaling (`vol_scale = 0.12`), GM(1,1) window selection (`gm_window = 6`), and cluster hybrid weighting (`cluster_w = 0.7`).
  - **Held-Out Evaluation Split:** `2004-03-11` to `2004-03-21` (`151,933` readings) — strictly later, unseen data used for all reported evaluations.

---

## 3. Experimental Methodology

Both the **sensor node** (`SensorNode`) and **central sink** (`SinkNode`) run an identical causal predictor (`SharedPredictor`) updated strictly from the sink's reconstructed stream $\tilde{x}_t$:

1. At step $t$, both sensor and sink compute $\hat{x}_t = f(\tilde{x}_{<t})$.
2. The sensor measures $x_t$ and checks $|x_t - \hat{x}_t| > \tau_t$:
   - **Transmit:** Sensor sends $x_t$; both set $\tilde{x}_t = x_t$.
   - **Suppress:** Sensor sends nothing; both set $\tilde{x}_t = \hat{x}_t$.
3. Because both nodes update their predictors from $\tilde{x}_t$ (never untransmitted $x_t$), sensor and sink states stay bit-for-bit synchronized (verified by unit tests and runtime assertions).

### Compared Policies & Predictors
- **Send Every Reading (`always_send`):** Transmits every reading (`0%` reduction, `0.000 °C` error reference).
- **Fixed-Threshold (`fixed_threshold`):** Constant tolerance $\tau \in \{0.05, 0.10, \dots, 1.00\}^\circ\text{C}$ using **Last-Value Persistence** ($\hat{x}_t = \tilde{x}_{t-1}$).
- **Adaptive-Threshold (`adaptive_threshold`):** Adjusts $\tau_t \in [\tau_{\min}, \tau_{\max}]$ using causal EMA volatility $v_t = \beta |x_{t-1}-x_{t-2}| + (1-\beta)v_{t-1}$ ($\beta=0.20, s=0.12$):
  $$\tau_t = \tau_{\min} + (\tau_{\max} - \tau_{\min}) \exp(-v_t / s)$$
  Shrinks tolerance during rapid ramps and widens tolerance during stable periods.
- **Predictor Complexity Ablation:** Compares `persistence`, `ewma` ($\alpha=0.7$), and `linear` (5-point causal OLS trend).

---

## 4. Key Results (Held-Out Evaluation: Mar 11 – Mar 21, 2004)

### 4.1 Communication vs. Reconstruction Error (`persistence` predictor, `151,933` readings)

| Policy | Threshold (°C) | TX Sent | TX Reduction (%) | MAE (°C) | RMSE (°C) | Within ±0.5 °C (%) | Within ±1.0 °C (%) | Est. TX+Comp Savings (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Send Every Reading | — | 151,933 | 0.00% | 0.000 | 0.000 | 100.00% | 100.00% | 0.00% |
| Fixed-Threshold | 0.10 | 15,652 | 89.70% | 0.041 | 0.051 | 100.00% | 100.00% | 89.69% |
| Fixed-Threshold | 0.25 | 6,617 | 95.64% | 0.106 | 0.129 | 100.00% | 100.00% | 95.64% |
| Fixed-Threshold | 0.40 | 4,084 | 97.31% | 0.173 | 0.207 | 100.00% | 100.00% | 97.30% |
| Fixed-Threshold | 0.50 | 3,116 | **97.95%** | 0.221 | 0.265 | **100.00%** | 100.00% | 97.94% |
| Fixed-Threshold | 0.75 | 1,937 | 98.73% | 0.331 | 0.395 | 74.40% | 100.00% | 98.72% |
| Fixed-Threshold | 1.00 | 1,340 | 99.12% | 0.440 | 0.525 | 59.00% | 100.00% | 99.11% |
| Adaptive-Threshold | 0.05–0.25 | 9,052 | 94.04% | 0.093 | 0.115 | 100.00% | 100.00% | 93.96% |
| Adaptive-Threshold | 0.10–0.35 | 6,302 | 95.85% | 0.134 | 0.163 | 100.00% | 100.00% | 95.77% |
| Adaptive-Threshold | 0.10–0.50 | 4,695 | 96.91% | 0.192 | 0.233 | 100.00% | 100.00% | 96.83% |
| Adaptive-Threshold | 0.15–0.65 | 3,519 | 97.68% | 0.249 | 0.302 | 90.37% | 100.00% | 97.60% |
| Adaptive-Threshold | 0.20–0.80 | 2,785 | 98.17% | 0.313 | 0.376 | 77.78% | 100.00% | 98.08% |
| Adaptive-Threshold | 0.25–1.00 | 2,215 | 98.54% | 0.384 | 0.463 | 66.36% | 100.00% | 98.46% |

### 4.2 Predictor Complexity Ablation at $\tau = 0.50^\circ\text{C}$ (Held-Out Eval)

| Base Predictor | TX Sent | TX Reduction (%) | MAE (°C) | RMSE (°C) | Est. Compute Energy (mJ) |
|---|---:|---:|---:|---:|---:|
| `persistence` (last reading) | **3,116** | **97.95%** | 0.221 | 0.265 | **7.60** |
| `ewma` ($\alpha=0.70$) | 4,109 | 97.30% | 0.271 | 0.300 | 27.35 |
| `gm11` (rolling GM(1,1), $w=6$) | 14,270 | 90.61% | **0.197** | **0.246** | 303.87 |
| `linear` (5-point OLS) | 14,761 | 90.28% | 0.198 | **0.246** | 182.32 |

*(APSCT verification note: Openly indexed metadata confirms APSCT combines data-driven clustering with a modified rolling GM(1,1) model and confidence-interval bounds, but the full Springer article is paywalled; therefore, our grey baseline implements standard rolling GM(1,1) rather than claiming to reproduce APSCT's exact proprietary modifications.)*

### 4.3 Staged APSCT Extensions: Spatial Analysis, Clustering & Fair Held-Out Comparison

1. **Spatial Analysis (`src/spatial_analysis.py`, Tuning Split Only):**
   - Across the 28 pairs of the 8 selected motes, Euclidean distance (`mote_locs.txt`) strongly anti-correlates with temperature correlation (**Pearson $r = -0.906$**; $\Delta T$ correlation **$r = -0.830$**).
   - Agglomerative clustering on the tuning split groups the motes into 3 spatial-temporal clusters:
     - **Cluster 0:** `M3` (Cluster Head), `M41` ($d = 20.2\text{ m}$, $r = 0.924$, tuning mean offset $+0.335^\circ\text{C}$)
     - **Cluster 1:** `M22` (Cluster Head, isolated west-side mote)
     - **Cluster 2:** `M48` (Cluster Head), `M44, M47, M49, M51` ($d = 5.7\text{–}13.0\text{ m}$, $r = 0.932\text{–}0.985$)

2. **Fair Held-Out Comparison at $\tau = 0.50^\circ\text{C}$ (Same `151,933` Readings, Mar 11–21):**

| Scheme | TX Sent (CH + Member) | TX Reduction (%) | MAE (°C) | RMSE (°C) | Within ±0.5 °C | Est. Uniform TX+Comp Savings | Est. LEACH Spatial Radio (mJ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always Send | 151,933 | 0.00% | 0.000 | 0.000 | 100.00% | 0.00% | 2,080.13 |
| Independent (`persistence`) | **3,116** | **97.95%** | 0.221 | 0.265 | 100.00% | **97.94%** | **42.77** |
| Cluster Hybrid (`persistence` CH, $w=0.7$) | 3,294 (960 + 2,334) | 97.83% | 0.218 | 0.262 | 100.00% | 97.82% | 43.56 |
| Independent (`ewma`) | 4,109 | 97.30% | 0.271 | 0.300 | 100.00% | 97.27% | 56.42 |
| Cluster Hybrid (`gm11` CH, $w=0.7$) | 9,661 (5,684 + 3,977) | 93.64% | 0.206 | 0.257 | 100.00% | 93.31% | 128.92 |
| Independent (`gm11`, $w=6$) | 14,270 | 90.61% | 0.197 | 0.246 | 100.00% | 90.27% | 195.38 |
| Independent (`linear`, 5-pt) | 14,761 | 90.28% | 0.198 | 0.246 | 100.00% | 90.08% | 202.06 |
| Cluster Representative Only (`persistence` CH) | 63,930 (960 + 62,970) | 57.92% | **0.135** | **0.209** | 100.00% | 57.91% | 842.95 |

### 4.4 Main Takeaways
1. **Large communication savings within tight error bounds:** Using simple persistence with $\tau = 0.50^\circ\text{C}$ eliminates **97.95%** of transmissions (`151,933` → `3,116` packets) while keeping **100%** of reconstructed temperatures within `±0.50 °C` (`RMSE = 0.265 °C`).
2. **Adaptive thresholding did not outperform fixed thresholding globally:** Although adaptive `0.10–0.50 °C` achieves lower RMSE (`0.233 °C`) than fixed `0.50 °C` (`0.265 °C`), fixed `0.40 °C` achieves *both* higher transmission reduction (`97.31%` vs `96.91%`) and lower RMSE (`0.207 °C` vs `0.233 °C`). Shrinking $\tau_t$ during rapid morning warm-ups triggers extra packets without beating a slightly tighter constant threshold on the global Pareto frontier.
3. **Extrapolative predictors (`linear` and standard rolling `gm11`) increase transmissions on stepped indoor temperature:** Both `linear` (`90.28%` TX reduction) and raw rolling `gm11` (`90.61%`) overshoot at ramp-to-plateau transitions, sending ~4.6× more packets than `persistence` (`97.95%`) while increasing compute energy.
4. **Spatial clustering helps stabilize complex CH predictors, but naive spatial replacement hurts:** Pure `cluster_representative` (`57.92%` savings) suffers because time-varying indoor thermal offsets between nearby motes trigger `62,970` member corrections. By contrast, `cluster_hybrid` preserves `97.83%` savings with slightly lower RMSE (`0.262 °C`) for persistence, and substantially improves over independent `gm11` (`93.64%` vs `90.61%` savings, `128.92` vs `195.38 mJ` estimated LEACH radio energy).

---

## 5. Visualizations

- [Tradeoff Curves (TX Reduction vs. RMSE & ±0.5 °C Compliance)](results/figures/tradeoff_curves.png)
- [Mote 22 Time-Series Reconstruction & Adaptive Threshold Dynamics](results/figures/timeseries_mote22.png)
- [Per-Mote Transmission Reduction & RMSE Breakdown](results/figures/per_mote_comparison.png)
- [Predictor Complexity Ablation (Persistence, EWMA, Linear, GM(1,1))](results/figures/predictor_ablation.png)
- [Model-Based Energy Estimate Breakdown](results/figures/energy_breakdown.png)
- [Spatial Clusters & Distance–Correlation Decay](results/figures/spatial_analysis.png)
- [Fair Staged Comparison: Independent vs. Clustered & Grey Models](results/figures/apsct_staged_comparison.png)

---

## 6. Analytical Energy Model & Limitations

- **Energy Model Assumptions (`src/metrics.py`):** Models a Mica2Dot/CC1000-class node with `600 µJ/packet` radio TX (`~45 mW × 13.3 ms`), `10 µJ/sample` sensing, and ATmega128L compute estimates (`0.05 µJ` persistence, `0.18 µJ` EWMA, `1.20 µJ` 5-pt OLS, `+0.45 µJ` adaptive volatility overhead). Under these assumptions, baseline TX+compute energy drops from `91.16 J` to `1.88 J` (Fixed `0.50 °C`) and `2.89 J` (Adaptive `0.10–0.50 °C`).
- **Critical Limitations:**
  1. **Not hardware power measurement:** Transmission reduction is **not** identical to real battery savings. Real WSN hardware incurs idle listening, duty-cycling wakeups, MAC collisions, multi-hop forwarding, and packet loss/retransmissions not captured by a dataset-only simulation. All reported Joules/millijoules are **estimated** from analytical models (`600 µJ/packet` uniform and LEACH $d^2$ radio parameters).
  2. **APSCT full-text access limitation:** Because the full Springer paper (`10.1007/s10776-020-00496-2`) is behind a publisher paywall, our clustered and GM(1,1) extensions are **APSCT-inspired** baselines using confirmed architectural concepts (data-driven spatial clustering, cluster heads, rolling GM(1,1)) rather than exact reproductions of the paper's internal equations or cluster-head rotation protocol.
  3. **Post-March-21 hardware degradation excluded:** Evaluating on `2004-02-28` to `2004-03-21` isolates normal indoor dynamics; real deployments also require fault detection for low-voltage sensor saturation (`122.153 °C`).

---

## 7. Repository Structure & Reproduction

```text
├── data/
│   ├── raw/                  # data.zip & mote_locs.txt
│   └── processed/            # Cached cleaned 8-mote subset CSV
├── results/
│   ├── figures/              # PNG plots
│   ├── data_quality_report.json
│   ├── spatial_clusters.csv
│   ├── spatial_pairs_tune.csv
│   ├── spatial_summary.json
│   ├── tuning_sweep.csv
│   ├── eval_sweep.csv
│   ├── predictor_ablation.csv
│   ├── fair_apsct_comparison.csv
│   ├── per_mote_eval.csv
│   └── summary.json
├── src/
│   ├── data_loader.py        # Raw audit, cleaning, chronological split
│   ├── spatial_analysis.py   # Tuning-split spatial correlation & clustering
│   ├── predictors.py         # Causal SensorNode / SinkNode simulators (incl. GM(1,1))
│   ├── cluster_predictor.py  # Cluster-representative & cluster-hybrid simulators
│   ├── metrics.py            # Error, savings, and analytical energy model
│   ├── plotting.py           # Matplotlib visualizations
│   └── run_experiments.py    # End-to-end experiment runner
├── tests/
│   └── test_predictors.py    # Sync, causality, GM(1,1), cluster, and metric tests
└── requirements.txt
```

Run experiments and unit tests:
```bash
pip install -r requirements.txt
python -m src.run_experiments
python -m unittest discover -s tests -v
```
