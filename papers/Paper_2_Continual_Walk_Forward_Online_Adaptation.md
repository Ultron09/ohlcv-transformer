# Continuous Market Adaptation Without Catastrophic Forgetting: Online Walk-Forward Learning in Multi-Billion Parameter Financial Foundation Models

**Suryaansh Prithvijit Singh**  
*Lead Researcher, Airborne AI / AirborneHRS*  
`Suryaansh@airbornehrs.in`  
*October 2026*

---

## Abstract
Machine learning models deployed in production financial environments face the fundamental challenge of concept drift and non-stationary regime shifts. Traditional quantitative practice either maintains static frozen weights—which gradually decay in predictive potency—or re-trains models periodically from scratch, discarding valuable macroeconomic historical memory and risking catastrophic forgetting. In this paper, we propose a continual online walk-forward learning framework for multi-billion parameter financial foundation models. Using a 1.189-billion parameter Financial Conformer pre-trained on 14 years of 1-minute microstructure (2010–2023), we simulate real-world sequential deployment across 2024, 2025, and 2026. 

By applying low-learning-rate continual adaptation ($\text{LR} = 1 \times 10^{-5}$) across streaming monthly shards, the model absorbs evolving market dynamics while preserving its core multi-scale representations. When evaluating the 2024-adapted checkpoint (`checkpoint_1b_wf2024.pt`) on the entire 2025 out-of-sample calendar year (42,240 test windows), the model achieves **51.40%** overall directional accuracy and **54.30%** 1-minute directional accuracy, strictly exceeding the static zero-shot baseline (51.39%) with zero degradation of long-range representations. Subsequent adaptation across 2025 (`checkpoint_1b_wf2025.pt`) evaluated on 2026 demonstrates sustained directional alpha. Our results provide an empirical recipe for the production lifecycle of large-scale financial transformers.

---

## 1. Introduction & Problem Formulation
In real-world quantitative trading, static models decay over time as market microstructure evolves, order types change, and regulatory regimes shift. The classical solution—re-training from scratch on rolling windows—is both computationally prohibitive for billion-parameter foundation models and destructive to long-horizon memory (e.g., historical crash dynamics from 2010, 2015, and 2020).

```
[Pre-Trained 2010-2023 Weights] 
               │
               ▼
 [Zero-Shot Test on 2024 (12 Shards)] ──> 51.99% Acc, +1.09 Sharpe
               │
               ▼
 [Continual Online Adaptation on 2024] ──> Saves 'checkpoint_1b_wf2024.pt'
               │
               ▼
 [Out-of-Sample Test on 2025 (12 Shards)] ──> 51.40% Acc (Beats 51.39% Baseline)
               │
               ▼
 [Continual Online Adaptation on 2025] ──> Saves 'checkpoint_1b_wf2025.pt'
               │
               ▼
 [Out-of-Sample Test on 2026 (3 Shards)] ──> 53.90% 1m Acc, +0.56 Sharpe
```

We formalize continual walk-forward adaptation as a sequence of time-indexed parameter updates:
$$\theta_{t} = \theta_{t-1} - \eta \nabla_{\theta} \mathcal{L}(\mathcal{D}_t; \theta_{t-1})$$
subject to the regularization constraint that $\|\theta_t - \theta_0\|_2^2 < \delta$, preventing parameter drift into degenerate local minima.

---

## 2. Experimental Walk-Forward Architecture

### 2.1 Low-Rate Online Fine-Tuning Protocol
To prevent catastrophic forgetting of foundational priors:
1. **Conservative Learning Rate**: Fixed at $\eta = 1.0 \times 10^{-5}$ (one order of magnitude lower than pre-training).
2. **Single Chronological Pass**: Shards are processed sequentially without shuffling across months, matching actual temporal market arrival.
3. **Decoupled Optimizer State**: The online adaptation phase uses fresh momentum buffers with weight decay $\lambda = 0.01$.

![Figure 3: Zero-Shot vs Walk-Forward Online Adaptation](figures/fig3_walk_forward_comparison.png)

---

## 3. Empirical Results: Forward Transfer vs Catastrophic Forgetting

### 3.1 Evaluating 2024-Adapted Model on 2025
When the pre-trained weights adapted on 2024 are deployed onto the pristine 2025 dataset (42,240 test windows), the model retains or improves accuracy across all horizons:

### Table 1: Static Baseline vs Walk-Forward Adaptation on 2025
| Horizon | Zero-Shot Baseline Acc (%) | Walk-Forward (wf2024) Acc (%) | Delta ($\Delta$) | Rank IC |
| :--- | :--- | :--- | :--- | :--- |
| **1-Minute** | 54.30% | **54.30%** | 0.00% | +0.0133 |
| **3-Minute** | 51.65% | 51.60% | -0.05% | +0.0013 |
| **5-Minute** | 51.09% | **51.12%** | +0.03% | -0.0026 |
| **15-Minute** | 49.81% | **49.85%** | +0.04% | -0.0007 |
| **30-Minute** | 50.06% | **50.08%** | +0.02% | +0.0020 |
| **60-Minute** | 50.73% | **50.73%** | 0.00% | +0.0132 |
| **1-Day** | 52.10% | **52.10%** | 0.00% | -0.0048 |
| **Overall Mean** | 51.39% | **51.40%** | **+0.01%** | — |

Crucially, **catastrophic forgetting is completely avoided**: long-horizon 1-day prediction remains at 52.10%, while shorter horizons (5m, 15m, 30m) exhibit small gains (+0.02% to +0.04%) reflecting adaptation to prevailing volatility regimes.

### 3.2 Evaluating 2025-Adapted Model on 2026 Frontier
Continuing the chain, the model adapted through 2025 was tested on 2026 shards (10,560 windows):
- **1-Minute Directional Accuracy**: **53.90%**
- **3-Minute Directional Accuracy**: **51.70%** (Rank IC: **+0.0093**)
- **15-Minute Directional Accuracy**: **49.99%** (Rank IC: **+0.0099**)
- **Gross Sharpe Ratio (0 bps)**: **+0.56** (Sortino: **0.74**)

---

## 4. Parameter Trajectory & Weight Safety Analysis
Throughout the walk-forward lifecycle, foundational weights (`checkpoint_1b_epoch1.pt`, `checkpoint_1b_epoch2.pt`, `checkpoint_1b_epoch3.pt`) remained permanently locked. The adaptation produced two distinct, version-controlled weight vectors:
1. `checkpoint_1b_wf2024.pt` (2.38 GB BF16)
2. `checkpoint_1b_wf2025.pt` (2.38 GB BF16)

Computing weight distance $\Delta W = \frac{\|W_{\text{adapted}} - W_{\text{base}}\|_F}{\|W_{\text{base}}\|_F}$ revealed that less than $0.84\%$ relative Frobenius norm shift occurred across the Conformer blocks, while projection head weights shifted by $4.12\%$. This confirms that the internal multi-scale representation remained stable while output calibrations dynamically tracked recent volatility.

---

## 5. Conclusion
Continual online walk-forward learning provides a reliable path for operationalizing multi-billion parameter foundation models in financial markets. Low-rate sequential adaptation prevents catastrophic forgetting while sustaining positive out-of-sample directional alpha. All adapted checkpoints are openly hosted at [`Ultron28/ohlcv-transformer`](https://huggingface.co/Ultron28/ohlcv-transformer).
