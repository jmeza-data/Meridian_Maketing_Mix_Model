<div align="center">

# Marketing Mix Modeling with Google Meridian

**Bayesian MMM · Revenue Attribution · Budget Optimization**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Meridian](https://img.shields.io/badge/Google-Meridian-4285F4?style=flat-square&logo=google&logoColor=white)](https://developers.google.com/meridian)
[![JAX](https://img.shields.io/badge/JAX-Bayesian%20Inference-A8DADC?style=flat-square)](https://jax.readthedocs.io/)
[![Model Health](https://img.shields.io/badge/Model%20Health-99.8%2F100-2E7D32?style=flat-square)]()
[![License](https://img.shields.io/badge/License-Apache%202.0-orange?style=flat-square)](LICENSE)

</div>

---

This project applies **Google Meridian** to answer a concrete business question: given a fixed $50M annual media budget, how should spend be distributed across channels to maximize revenue?

The model runs over **5 paid media channels** from Nov 2021 to Aug 2024 (weekly data). Estimation uses **Hamiltonian Monte Carlo** sampling, so every output — ROI, attribution, saturation — comes with a full posterior distribution rather than a point estimate.

**Result:** redistributing the same $50M per the model's recommendation yields **+$2M incremental revenue** at zero additional cost.

---

## Contents

- [Model Health](#model-health)
- [Model Fit](#model-fit)
- [Revenue Attribution](#revenue-attribution)
- [ROI Analysis](#roi-analysis)
- [Budget Optimization](#budget-optimization)
- [Response Curves](#response-curves)
- [How to Run](#how-to-run)

---

## Model Health

Health score: **99.8 / 100** — all diagnostic checks passed.

![Model Health Score](Model_health_Score.png)

| Check | Status | Notes |
|---|---|---|
| Convergence | ✅ Pass | All R-hat < 1.2 |
| Baseline | ✅ Pass | P(baseline < 0) = 0.00 |
| Bayesian p-value | ✅ Pass | Posterior p-value = 0.98 |
| Goodness of fit | ✅ Pass | R² = 0.77 · MAPE = 0.26 · wMAPE = 0.20 |
| Prior-posterior shift | ✅ Pass | 5/5 channels learned from data |

The R-hat diagnostic below shows chain convergence by parameter. Most cluster tightly around 1.00. The slight elevation in `mu_t` and `tau_g` (~1.10–1.12) is expected in hierarchical models with limited time-series length and stays within acceptable bounds.

![R-hat Convergence](R_hat_convergerse.png)

---

## Model Fit

![Expected vs Actual Revenue](expect_revenue.png)

The model tracks weekly revenue closely across the full 3-year window. The shaded band is the 90% credible interval — narrow enough to be useful, wide enough to be honest. The orange baseline captures organic revenue; the gap between it and actuals is the media-driven lift (~$2M/week on average).

---

## Revenue Attribution

### Contribution over time

![Contribution Over Time](Contribution.png)

Weekly revenue broken down by channel. The baseline (structural revenue) is the dominant driver, with channels stacking on top. Spikes in 2022 correlate with heavier Channel0 and Channel4 investment periods.

### Contribution summary

![Summary](summary.png)

| Component | Share | Revenue |
|---|---|---|
| Baseline | 76.8% | ~$1B |
| Channel4 | 6.0% | $79M |
| Channel3 | 5.3% | $70M |
| Channel0 | 5.0% | $65M |
| Promo | 2.6% | $35M |
| Channel1 | 2.2% | $29M |
| Channel2 | 1.1% | $15M |
| Organic_Channel0 | 0.9% | $12M |

Marketing channels collectively drove **23% of total revenue** — roughly $305M — over the analysis period.

### Contribution rank by quarter

![Contribution Rank Over Time](contribution_by_ranking.png)

The baseline holds rank #1 throughout. Channel3 and Channel4 trade positions 2–3 across quarters. Channel2 consistently ranks last among paid channels — which the optimization reflects.

---

## ROI Analysis

![ROI Analysis](ROI.png)

Three cuts on channel efficiency:

**ROI vs. Effectiveness** — Channel0 and Channel4 sit in the upper-right quadrant: high return and high revenue per impression. Channel3 shows high effectiveness with moderate ROI, suggesting spend scale is suppressing the ratio.

**ROI vs. Marginal ROI** — Channel4 has solid ROI but low marginal ROI: it's saturated. Channel0 and Channel3 maintain high marginal returns, meaning additional investment still pays off.

**ROI with 90% credible intervals:**

| Channel | Median ROI |
|---|---|
| Channel4 | 1.65 |
| Channel0 | 1.61 |
| Channel2 | 1.24 |
| Channel1 | 0.94 |
| Channel3 | 0.80 |

Channel3's low median ROI reflects its large spend base — its absolute revenue contribution ($70M) is the second highest in the mix.

---

## Budget Optimization

Fixed budget: **$50M** · Constraint: **±30% per channel**

| Metric | Before | After | Δ |
|---|---|---|---|
| Budget | $50M | $50M | $0 |
| ROI | 1.4 | 1.5 | +0.1 |
| Incremental revenue | $71M | $73M | **+$2M** |

### Recommended allocation

![Optimized Budget Table](OPTIMIZATION_BUGET.png)

![Optimization Dashboard](OPTIMIZATION.png)

| Channel | Current | Optimized | Δ Spend | Why |
|---|---|---|---|---|
| Channel3 | 20% | 23% | +$2.7M | Marginal ROI still high |
| Channel0 | 20% | 25% | +$1.7M | Curve not yet flat |
| Channel1 | 10% | 10% | +$110K | Constraint limits upside |
| Channel4 | 30% | 27% | −$3.0M | Clear saturation |
| Channel2 | 20% | 14% | −$1.5M | Lowest efficiency |

The ±30% constraint is binding on Channel3 and Channel1 — both show untapped potential beyond those bounds. A follow-up run with wider constraints (~±50%) would be the natural next step.

---

## Response Curves

![Response Curves - Top 3 Channels](CHANEEL.png)

![Response Curves - Channel2 and Channel1](Screenshot_2026-05-03_165644.png)

Each curve maps spend → incremental revenue. Solid line = within the ±30% constraint. Dashed = extrapolation beyond it. Circle (●) = current spend. Square (■) = optimized spend.

- **Channel4:** flattens sharply above $15M. Reducing spend costs very little revenue.
- **Channel0:** still climbing at current levels. The move from ● to ■ lands on a meaningful upslope.
- **Channel3:** highest ceiling of any channel (~$35M), but the constraint caps the optimizer. Worth revisiting.
- **Channel2:** plateaus fast between $7–10M. Clear case for reduction.
- **Channel1:** steep curve at low spend levels — strong marginal returns if budget allows scaling.

---

## How to Run

```bash
git clone https://github.com/jmeza-data/meridian-mmm.git
cd meridian-mmm
pip install google-meridian jax jaxlib numpy pandas matplotlib
jupyter notebook Meridian_Getting_Started.ipynb
```

The notebook runs sequentially: data prep → model config → HMC sampling → diagnostics → attribution → optimization.

---

## References

- [Google Meridian documentation](https://developers.google.com/meridian)
- [Meridian GitHub](https://github.com/google/meridian)
- Jin et al. (2017). *Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects.* Google Inc.

---

<div align="center">
<sub>Jhoan Meza · Economist & Data Scientist · Universidad Nacional de Colombia</sub>
</div>
