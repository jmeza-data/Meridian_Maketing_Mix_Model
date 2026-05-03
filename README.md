<div align="center">

<img src="https://www.gstatic.com/devrel-devsite/prod/v45f814e29db3fb0df9ac9a6a03a74ef55ae1efcf716e4c7b53685e33eb851c1c/cloud/images/favicons/onecloud/super_cloud.png" width="80" alt="Google Cloud"/>

# Marketing Mix Modeling with Google Meridian

### End-to-end Bayesian MMM — from data ingestion to budget optimization

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Meridian](https://img.shields.io/badge/Google-Meridian-4285F4?style=flat-square&logo=google&logoColor=white)](https://developers.google.com/meridian)
[![JAX](https://img.shields.io/badge/JAX-Bayesian%20Inference-A8DADC?style=flat-square)](https://jax.readthedocs.io/)
[![Model Health](https://img.shields.io/badge/Model%20Health-99.8%20%2F%20100-2E7D32?style=flat-square)](/)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange?style=flat-square)](LICENSE)

**Author:** Jhoan Meza &nbsp;·&nbsp; Economist & Junior Data Scientist &nbsp;·&nbsp; Bogotá, Colombia  
**Stack:** Python · JAX · Meridian · Jupyter · Bayesian Inference · Budget Optimization

---

</div>

## Table of Contents

- [About the Project](#about-the-project)
- [Repository Structure](#repository-structure)
- [Methodology](#methodology)
- [Model Health & Diagnostics](#model-health--diagnostics)
- [Model Fit](#model-fit)
- [Revenue Attribution](#revenue-attribution)
- [ROI Analysis](#roi-analysis)
- [Budget Optimization](#budget-optimization)
- [Response Curves](#response-curves)
- [Key Findings](#key-findings)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [References](#references)

---

## About the Project

This project implements a full **Marketing Mix Model (MMM)** using **Google Meridian**, an open-source Bayesian framework designed for causal marketing measurement. The model quantifies the incremental revenue contribution of each marketing channel and identifies the optimal budget allocation to maximize return on investment.

The analysis covers **5 paid media channels** over a period spanning **November 2021 to August 2024**, using weekly granularity. The model is estimated via **Hamiltonian Monte Carlo (HMC)** sampling, offering full posterior distributions for all parameters — including ROI, saturation curves, and adstock effects.

> **Business question:** *Given a fixed $50M annual budget, how should spend be distributed across channels to maximize incremental revenue?*

---

## Repository Structure

```
meridian-mmm/
│
├── Meridian_Getting_Started.ipynb   # Main analysis notebook
├── README.md                        # Project documentation
│
└── assets/                          # Output visualizations
    ├── Model_health_Score.png
    ├── expect_revenue.png
    ├── R_hat_convergerse.png
    ├── summary.png
    ├── Contribution.png
    ├── contribution_by_ranking.png
    ├── ROI.png
    ├── CHANEEL.png
    ├── OPTIMIZATION.png
    ├── OPTIMIZATION_BUGET.png
    └── Screenshot_channels.png
```

---

## Methodology

Google Meridian uses a **hierarchical Bayesian regression** framework with the following core components:

| Component | Description |
|-----------|-------------|
| **Adstock** | Models carryover effects of advertising across time (geometric decay) |
| **Saturation** | Hill function capturing diminishing returns as spend increases |
| **Baseline** | Organic revenue independent of media investment |
| **Priors** | Informative priors calibrated with domain knowledge |
| **Inference** | HMC / NUTS sampler via JAX for full posterior estimation |

The model structure follows:

```
Revenue_t = Baseline_t + Σ_c [β_c · hill(adstock(spend_c,t))] + ε_t
```

Where:
- `β_c` = channel-specific saturation coefficient
- `hill()` = Hill saturation function with shape & half-saturation parameters
- `adstock()` = geometric decay carryover transformation
- `ε_t ~ N(0, σ²)` = observation noise

---

## Model Health & Diagnostics

> Health Score: **99.8 / 100** — No major quality issues identified ✅

<div align="center">
<img src="assets/Model_health_Score.png" width="90%" alt="Model Health Score"/>
</div>

<br>

All five diagnostic checks passed:

| Check | Status | Detail |
|-------|--------|--------|
| **Convergence** | ✅ Pass | All R-hat values < 1.2 |
| **Baseline** | ✅ Pass | P(baseline < 0) = 0.00 |
| **Bayesian p-value** | ✅ Pass | Posterior p-value = 0.98 |
| **Goodness of fit** | ✅ Pass | R² = 0.7738 · MAPE = 0.2557 · wMAPE = 0.1998 |
| **Prior-posterior shift** | ✅ Pass | Model successfully learned from data (5/5 channels) |

### R-hat Convergence Diagnostic

The R-hat statistic measures chain convergence. Values close to **1.0** indicate that the MCMC chains have mixed well. Most parameters show R-hat ≈ 1.00–1.02, with only `mu_t` and `tau_g` reaching up to ~1.12 — within acceptable thresholds for complex hierarchical models.

<div align="center">
<img src="assets/R_hat_convergerse.png" width="80%" alt="R-hat Convergence Diagnostic"/>
</div>

---

## Model Fit

The chart below compares **expected revenue** (model prediction with 90% credible interval) vs. **actual revenue** across the full 3-year period. The orange baseline shows the organic component.

<div align="center">
<img src="assets/expect_revenue.png" width="90%" alt="Expected vs Actual Revenue"/>
</div>

**Interpretation:** The model tracks the actual revenue series closely throughout 2021–2024, with well-calibrated uncertainty bands. The gap between the baseline (orange) and actual revenue (green) represents the **incremental lift attributed to media investment**, consistently around $2M per week.

---

## Revenue Attribution

### Contribution by channel over time

<div align="center">
<img src="assets/Contribution.png" width="90%" alt="Revenue Contribution Over Time"/>
</div>

The stacked area chart shows weekly revenue decomposition. The **baseline** (dark blue) accounts for the structural floor of the business, while each channel's colored band represents its incremental contribution on top.

### Contribution summary

<div align="center">
<img src="assets/summary.png" width="90%" alt="Revenue Contribution Summary"/>
</div>

| Component | Revenue Share | Absolute Revenue |
|-----------|:---:|---:|
| **Baseline** | 76.8% | ~$1B |
| Channel4 | 6.0% | $79M |
| Channel3 | 5.3% | $70M |
| Channel0 | 5.0% | $65M |
| Promo | 2.6% | $35M |
| Channel1 | 2.2% | $29M |
| Channel2 | 1.1% | $15M |
| Organic_Channel0 | 0.9% | $12M |

> **77% of revenue is baseline** — marketing channels collectively drive **23% of total revenue** over the analysis period.

### Contribution rank over time

<div align="center">
<img src="assets/contribution_by_ranking.png" width="85%" alt="Contribution Rank Over Time"/>
</div>

This chart shows how each channel's **relative contribution rank** has shifted quarter by quarter. The baseline consistently holds rank #1. Channel3 and Channel4 have historically competed for positions 2–3, while Channel2 remains the lowest-performing paid channel throughout the period.

---

## ROI Analysis

<div align="center">
<img src="assets/ROI.png" width="90%" alt="ROI Analysis"/>
</div>

Three lenses for evaluating channel efficiency:

**ROI vs. Effectiveness (left):** Plots return on investment against effectiveness (revenue per impression). Channel0 and Channel4 dominate the upper-right quadrant — high ROI *and* high effectiveness. The bubble size represents media spend scale.

**ROI vs. Marginal ROI (center):** Channels with high ROI but low marginal ROI (Channel4) are in the **saturation phase** — initial investments paid off, but additional spend yields diminishing returns. Channel0 and Channel3 show both high ROI and high marginal ROI, indicating **room to scale**.

**ROI by channel with 90% credible interval (right):**

| Channel | Median ROI | Credible Interval |
|---------|:---:|---|
| Channel0 | 1.61 | Wide — uncertainty in spend range |
| Channel4 | 1.65 | Wide |
| Channel2 | 1.24 | Moderate |
| Channel1 | 0.94 | Below breakeven risk |
| Channel3 | 0.80 | Lowest — but high volume |

---

## Budget Optimization

The optimizer redistributes the same **$50M budget** across channels subject to a **±30% constraint** per channel, maximizing expected incremental revenue.

### Scenario summary

| Metric | Non-optimized | Optimized | Delta |
|--------|:---:|:---:|:---:|
| **Total budget** | $50M | $50M | $0 |
| **ROI** | 1.4 | 1.5 | +0.1 |
| **Incremental revenue** | $71M | $73M | **+$2M** |

### Recommended allocation

<div align="center">
<img src="assets/OPTIMIZATION_BUGET.png" width="55%" alt="Optimized Budget Allocation Table"/>
</div>

<br>

<div align="center">
<img src="assets/OPTIMIZATION.png" width="95%" alt="Budget Optimization Dashboard"/>
</div>

**Reallocation logic:**

| Channel | Non-opt. share | Opt. share | Δ Spend | Signal |
|---------|:---:|:---:|:---:|---|
| Channel3 | 20% | 23% | **+$2.7M** | High marginal ROI — scale up |
| Channel0 | 20% | 25% | **+$1.7M** | Curve still steep — more headroom |
| Channel1 | 10% | 10% | +$110K | Stable — constraint limits upside |
| Channel4 | 30% | 27% | **−$3.0M** | Saturated — diminishing returns |
| Channel2 | 20% | 14% | **−$1.5M** | Low efficiency — reduce spend |

> **Insight:** $2M in additional revenue with zero additional budget — purely from reallocation toward channels with higher marginal return.

---

## Response Curves

Response curves show the relationship between spend and incremental revenue for each channel. The **solid line** marks the feasible range within the ±30% constraint; the **dashed line** extrapolates beyond it. Circles (●) mark current spend; squares (■) mark optimized spend.

<div align="center">
<img src="assets/CHANEEL.png" width="95%" alt="Response Curves - All Channels"/>
</div>

<br>

<div align="center">
<img src="assets/Screenshot_channels.png" width="70%" alt="Response Curves - Channel2 and Channel1"/>
</div>

**Reading the curves:**

- **Channel4 (green):** Curve flattens sharply above $15M → clearly in saturation. Reducing spend by $3M costs minimal revenue.
- **Channel0 (blue):** Curve still climbing at current spend level → each additional dollar generates meaningful return.
- **Channel3 (teal):** Largest theoretical ceiling (~$35M potential). The ±30% constraint prevents full exploitation — consider relaxing it in future runs.
- **Channel2 (red):** Curve plateaus quickly between $7M–$10M → reduce allocation.
- **Channel1 (orange):** Strong theoretical upside but current base spend is low. Constraint limits reallocation — a wider constraint window would allow significant increases here.

---

## Key Findings

1. **The model is highly reliable** — Health score of 99.8/100 with all diagnostics passing, R² = 0.77.

2. **Baseline dominates revenue** — 77% of revenue is organic or structural; media drives 23%, roughly $300M over the analysis window.

3. **Channel saturation is heterogeneous** — Channel4 has the highest spend share (30%) but shows clear saturation. Channel0 and Channel3 offer better marginal returns at current spend levels.

4. **$2M in free revenue exists** — Simply redistributing the existing $50M budget per the model's recommendation yields +$2M incremental revenue (+2.8% lift) at zero additional cost.

5. **The ±30% constraint is binding** — Channels like Channel3 and Channel1 show untapped potential beyond the constraint. A sensitivity analysis with wider bounds (±50%) is recommended as a next step.

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/jmeza-data/meridian-mmm.git
cd meridian-mmm
```

### 2. Install dependencies

```bash
pip install google-meridian
pip install jax jaxlib numpy pandas matplotlib
```

### 3. Launch the notebook

```bash
jupyter notebook Meridian_Getting_Started.ipynb
```

### 4. Execute all cells

The notebook is structured in sequential sections:
- Data loading & preprocessing
- Model configuration (priors, adstock, saturation)
- HMC sampling
- Diagnostics & model health
- Attribution analysis
- Budget optimization

---

## Requirements

| Package | Version |
|---------|---------|
| Python | ≥ 3.10 |
| google-meridian | ≥ 1.0 |
| JAX / JAXlib | ≥ 0.4 |
| NumPy | ≥ 1.24 |
| Pandas | ≥ 2.0 |
| Matplotlib | ≥ 3.7 |
| Jupyter | ≥ 7.0 |

---

## References

- [Google Meridian Documentation](https://developers.google.com/meridian)
- [Meridian GitHub Repository](https://github.com/google/meridian)
- Jin, Y. et al. (2017). *Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects.* Google Inc.
- Robyn Open-Source MMM — Meta Research (2022)
- Alkire, S. & Foster, J. (2011). *Counting and Multidimensional Poverty Measurement.* — *(Author's prior research in poverty economics)*

---

<div align="center">

**Jhoan Meza** · Economist & Junior Data Scientist  
Universidad Nacional de Colombia · Bogotá, Colombia  
[LinkedIn](https://linkedin.com/in/jmeza-data) · [GitHub](https://github.com/jmeza-data)

*This project is part of a professional portfolio in Marketing Mix Modeling and Bayesian Econometrics.*

</div>
