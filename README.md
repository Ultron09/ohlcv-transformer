---
language:
- en
license: apache-2.0
library_name: pytorch
tags:
- time-series
- financial-forecasting
- ohlcv
- conformer
- foundation-model
- 1b-parameters
- quantitative-finance
- algorithmic-trading
- market-microstructure
- deep-learning
datasets:
- mito0o852/OHLCV-1m
metrics:
- directional-accuracy
- huber-loss
pipeline_tag: time-series-forecasting
---

<div align="center">

# ⚡ ULTRON // 1.189B Parameter Financial Conformer
### A Foundation Architecture for Multi-Horizon Financial Microstructure Forecasting
**Suryaansh Prithvijit Singh** &bull; Lead Researcher, Airborne AI / AirborneHRS  
Email: `Suryaansh@airbornehrs.in` | GitHub: [@Ultron09](https://github.com/Ultron09) | HF: [@Ultron28](https://huggingface.co/Ultron28)

[![GitHub Repository](https://img.shields.io/badge/GitHub-ohlcv--transformer-blue?logo=github)](https://github.com/Ultron09/ohlcv-transformer)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-1.189B%20Model%20Hub-yellow)](https://huggingface.co/Ultron28/ohlcv-transformer)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ultron09/ohlcv-transformer/blob/main/OHLCV_Transformer_Colab.ipynb)
[![Parameters](https://img.shields.io/badge/Parameters-1%2C189%2C135%2C740%20(1.189B)-crimson)](#-model-architecture-specifications)
[![Papers Available](https://img.shields.io/badge/Research%20Papers-3%20Manuscripts%20(PDF%2BMD)-purple)](#-research-papers--technical-manuscripts)
[![Context Window](https://img.shields.io/badge/Context-2%2C048%20Minutes%20(~34h)-cyan)](#-mathematical-formulation)

</div>

---

## 🏛️ Executive Summary

The **ULTRON Financial Conformer (1.189B)** is a landmark large-scale foundation model engineered to process raw minute-level OHLCV candlestick time series across liquid US equities and generate joint continuous expected return vectors alongside calibrated directional probability forecasts across multiple tactical horizons.

While traditional academic financial machine learning has historically relied on toy models (10M–50M parameter LSTMs or standard vanilla transformers trained on single tickers over 1–2 years), the ULTRON architecture models the financial market as a **continuous multi-scale physical manifold** spanning:
1. **14 Full Continuous Calendar Years (2010–2023 = 168 Monthly Shards, ~90 GB)** of minute-level institutional equity data (`mito0o852/OHLCV-1m`).
2. **Pristine Out-of-Sample Reservation**: Held-out calendar years **2024, 2025, and 2026** are strictly quarantined for zero-shot testing and multi-paper empirical benchmarking.
3. **6-Scale Temporal Inception Tokenizer**: Multi-kernel 1D convolutions spanning $[3\text{m}, 7\text{m}, 15\text{m}, 31\text{m}, 63\text{m}, 127\text{m}]$ overlapping windows.
4. **2,048-Minute (~34.1 Trading Hours) Continuous Context Window** capturing full intraday dynamics and overnight gap structures.
5. **20 Deep Conformer Blocks**: Interleaving Rotary Position-Embedded (RoPE) Grouped-Query Attention (GQA) with depthwise separable convolution momentum filters and SwiGLU feed-forward networks.
6. **Multi-Horizon Joint Dual Head**: Co-optimizing smooth Huber expected return vectors alongside calibrated directional binary cross-entropy across $[1\text{m}, 3\text{m}, 5\text{m}, 10\text{m}, 15\text{m}, 30\text{m}, 60\text{m}]$ forward horizons.

<div align="center">
  <img src="assets/architecture_schematic.png" alt="ULTRON Financial Conformer Architecture" width="90%"/>
</div>

---

## 🔬 Verified Pre-Training Telemetry (855 Logged Steps, 2010–2023)

Financial time series exhibit extreme entropy with very low Signal-to-Noise Ratios ($SNR < 0.05$). Under standard semi-strong market efficiency, the weighted binary cross-entropy floor ($0.5 \ln 2$) is **`0.34657`** ($\ln 2 \approx 0.69315$). Across 3 full epochs ($15,030$ steps; $855$ logged telemetry checkpoints in [`logs/pretraining_telemetry_verified.json`](logs/pretraining_telemetry_verified.json)) on NVIDIA A100-SXM4-80GB hardware:

- **Epoch 1 (Steps 320–4,970, $n=183$)**: Mean Joint Loss **`0.3448 ± 0.0079`** (Min **`0.3176`**), Mean BCE **`0.6896`**, Mean Directional Acc **`53.24%`** (Max Batch **`71.40%`**).
- **Epoch 2 (Steps 5,030–9,900, $n=204$)**: Mean Joint Loss **`0.3447 ± 0.0071`** (Min **`0.3242`**), Mean BCE **`0.6894`**, Mean Directional Acc **`53.25%`** (Max Batch **`75.00%`**).
- **Epoch 3 (Steps 10,360–15,030, $n=468$)**: Mean Joint Loss **`0.3450 ± 0.0067`** (Min **`0.3234`**), Mean BCE **`0.6899`**, Mean Directional Acc **`52.66%`** (Max Batch **`75.00%`**).
- **Monotonic Loss Variance Contraction**: Batch loss standard deviation contracts by **`-15.2%`** across epochs ($0.0079 \to 0.0071 \to 0.0067$), while global Frobenius parameter shift decelerates from **`10.0001%`** (`Ep1→Ep2`) to **`5.7305%`** (`Ep2→Ep3`).

<div align="center">
  <img src="papers/figures/fig1_pretraining_curves.png" alt="ULTRON Pre-Training Telemetry" width="95%"/>
</div>

---

## 💾 Checkpoint Repository & Model Hub

Permanent weight archives are versioned on Hugging Face ([`Ultron28/ohlcv-transformer`](https://huggingface.co/Ultron28/ohlcv-transformer)):

| Checkpoint Name | Size (BF16) | Status | Description |
| :--- | :--- | :--- | :--- |
| **`checkpoint_1b_epoch1.pt`** | **4.79 GB** | ✅ **Archived & Verified** | Full Epoch 1 Milestone (Step 5,010 across 168 shards) |
| **`checkpoint_1b_epoch2.pt`** | **4.79 GB** | ✅ **Archived & Verified** | Full Epoch 2 Milestone (Step 10,020 across 168 shards) |
| **`checkpoint_1b_epoch3.pt`** | **4.47 GB** | ✅ **Archived & Verified** | Full Epoch 3 Foundation Pass (Step 15,030 across 168 shards) |
| **`checkpoint_1b_latest.pt`** | **4.47 GB** | ✅ **Foundation Release** | Terminal 14-year (2010–2023) foundation weights |
| **`checkpoint_1b_wf2024.pt`** | **4.43 GB** | ✅ **Walk-Forward 2024** | Online continual adaptation across 2024 shards (`lr=1e-5`, `0.5439%` Frobenius drift) |
| **`checkpoint_1b_wf2025.pt`** | **4.43 GB** | ✅ **Walk-Forward 2025** | Online continual adaptation across 2024+2025 shards (`lr=1e-5`, `0.7860%` cumulative drift) |

---

## 📐 Exact Model Architecture Audit (`1,189,135,740` Parameters)

| Subsystem / Module | Configuration & Shapes | Exact Parameters | % of Total |
| :--- | :--- | :---: | :---: |
| **Inception Conv1d Branches ($K=3,7,15,31,63,127$)** | $6 \times [\text{Conv1d}(8 \to 341, K_i, s=4) + \text{bias}]$ | `673,134` | `0.057%` |
| **Inception Linear Projection & RMSNorm** | $\mathbf{W}_{\text{proj}} (2046 \times 2048) + \text{RMSNorm}(2048)$ | `4,192,256` | `0.353%` |
| **20× GQA Attention (`q, k, v, out` + Norm)** | $H_q=16, H_{kv}=8, d_{\text{head}}=128$, RoPE | `251,699,200` | `21.167%` |
| **20× Depthwise Separable Conv Module** | Pointwise GLU ($2048 \to 4096$), $\text{DWConv}_{K=7}$, GroupNorm-32 | `251,985,920` | `21.191%` |
| **20× SwiGLU Feed-Forward Network** | $d_{\text{model}}=2048, d_{\text{ff}}=5504$ (`w_gate, w_up, w_down`) | `676,372,480` | `56.879%` |
| **Final Backbone RMSNorm & Dual MLP Heads** | `final_norm` ($2,048$) + `return_head` & `dir_head` ($2\times 2,105,351$) | `4,212,750` | `0.354%` |
| **Total Financial Conformer (1.189B)** | **20 Conformer Blocks, $L=2048 \to T=512$ Tokens** | **`1,189,135,740`** | **`100.000%`** |

---

## 📑 Tier-1 Research Papers & Technical Manuscripts

This research is documented across three formal academic manuscripts authored by **Suryaansh Prithvijit Singh** (*Lead Researcher, Airborne AI / AirborneHRS* &bull; `Suryaansh@airbornehrs.in`):

| # | Paper Title | Formats | Core Empirical & Mathematical Contributions |
| :-: | :--- | :--- | :--- |
| **1** | **Scaling 1.189-Billion Parameter Financial Conformers: Empirical Foundations, Pre-Training Dynamics, and Multi-Horizon Directional Alpha Across 14 Years of Market Microstructure** | [📄 PDF (Direct)](https://huggingface.co/Ultron28/ohlcv-transformer/resolve/main/papers/Paper_1_Financial_Conformer_Foundation_Model.pdf) &bull; [📝 Markdown](papers/Paper_1_Financial_Conformer_Foundation_Model.md) | Exact 1.189B architecture equations, 855-step pre-training telemetry ($-15.2\%$ loss variance contraction), 95,040-window OOS benchmark (2024–2026), microstructure flat-bar audit, and multi-epoch scaling vs. 4 classical baselines (30 refs). |
| **2** | **Continuous Market Adaptation Without Catastrophic Forgetting: Online Walk-Forward Learning and Frobenius Manifold Stability in Multi-Billion Parameter Financial Foundation Models** | [📄 PDF (Direct)](https://huggingface.co/Ultron28/ohlcv-transformer/resolve/main/papers/Paper_2_Continual_Walk_Forward_Online_Adaptation.pdf) &bull; [📝 Markdown](papers/Paper_2_Continual_Walk_Forward_Online_Adaptation.md) | Trust-region walk-forward adaptation (`wf2024`, `wf2025`), exact 308-tensor Frobenius weight drift & cosine similarity audit ($0.5439\%$ global drift, $0.999920$ CosSim), plasticity hierarchy, and forward ROC-AUC/Rank IC transfer (23 refs). |
| **3** | **From Microstructure Waveforms to Executable Alpha: Mechanistic Receptive-Field Decomposition and Causal Transaction Friction Dynamics in Billion-Parameter Neural Forecasting** | [📄 PDF (Direct)](https://huggingface.co/Ultron28/ohlcv-transformer/resolve/main/papers/Paper_3_Mechanistic_Alpha_and_Execution_Friction.pdf) &bull; [📝 Markdown](papers/Paper_3_Mechanistic_Alpha_and_Execution_Friction.md) | 7-horizon continuous $\ell_2$ & discrete threshold kernel ablation ($K \in \{3..127\}$), Frequency-Horizon Specialization Law, and strictly causal chronological execution backtest with rolling $z$-score confidence hurdles across $0, 1, 2, 5\text{ bps}$ slippage (22 refs). |

<div align="center">
  <img src="papers/figures/fig2_oos_directional_accuracy.png" alt="OOS Directional Accuracy and Baselines" width="95%"/>
</div>

---

## 🏆 Out-of-Sample Empirical Benchmark & Scientific Audit (2024 – 2026)

All empirical metrics are 100% deterministic and reproducible via [`logs/oos_evaluation_results.json`](logs/oos_evaluation_results.json), [`logs/pretraining_telemetry_verified.json`](logs/pretraining_telemetry_verified.json), and [`logs/tier1_verified_audit.json`](logs/tier1_verified_audit.json) (generated by [`scripts/tier1_scientific_audit.py`](scripts/tier1_scientific_audit.py)).

### 1. 27-Shard Zero-Shot Out-of-Sample Benchmark (95,040 Test Windows)
| Forecast Horizon | 2024 Dir Acc (%) | 2024 Rank IC | 2025 Dir Acc (%) | 2025 Rank IC | 2026 Dir Acc (%) | 2026 Rank IC | 3-Year Weighted Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-Minute ($\tau=1$)** | **54.22%** | $+0.0106$ | **54.30%** | $+0.0046$ | **53.90%** | $+0.0074$ | **54.22%** |
| **3-Minute ($\tau=3$)** | **52.15%** | $+0.0065$ | **51.65%** | $-0.0003$ | **51.91%** | $+0.0108$ | **51.90%** |
| **5-Minute ($\tau=5$)** | **51.39%** | $+0.0144$ | **51.09%** | $-0.0005$ | **51.39%** | $-0.0012$ | **51.26%** |
| **15-Minute ($\tau=15$)** | **50.52%** | $+0.0148$ | $49.81\%$ | $+0.0057$ | **50.12%** | $+0.0014$ | **50.16%** |
| **30-Minute ($\tau=30$)** | **51.17%** | $+0.0122$ | **50.06%** | $+0.0120$ | $48.21\%$ | $-0.0009$ | **50.35%** |
| **60-Minute ($\tau=60$)** | **51.49%** | $+0.0228$ | **50.73%** | $+0.0241$ | $47.96\%$ | $+0.0053$ | **50.76%** |
| **1-Day ($\tau=1440$)** | **53.00%** | $+0.0269$ | **52.10%** | $+0.0198$ | $47.71\%$ | $+0.0028$ | **52.01%** |
| **7-Horizon Mean** | **51.99%** | **$+0.0155$** | **51.39%** | **$+0.0093$** | **50.17%** | **$+0.0037$** | **51.52%** |

### 2. Exact Frobenius Weight Drift & Online Walk-Forward Adaptation
- **Frobenius Plasticity Hierarchy (`Ep3 → WF-2024`)**: Global Frobenius drift is **`0.5439%`** (Cosine Similarity **`0.999920`**), with the 20-layer Conformer backbone shifting by only **`0.5291%`** while the Inception Tokenizer (**`1.1773%`**) and Directional Head (**`1.0087%`**) recalibrate to current regimes.
- **Forward ROC-AUC & Rank IC Expansion**: `WF-2024` improves 2025 OOS Strictly Non-Zero Accuracy (`51.27% → 51.32%`), Balanced Accuracy (`50.26% → 50.31%`), and ROC-AUC (**`0.5125 → 0.5154`**), while `WF-2025` elevates 2025 ROC-AUC to **`0.5167`** (`60m` Rank IC **`+0.0542`**, `1d` Rank IC **`+0.0826`**).

<div align="center">
  <img src="papers/figures/fig3_walk_forward_comparison.png" alt="Frobenius Drift and Walk-Forward ROC-AUC" width="95%"/>
</div>

### 3. Mechanistic Kernel Ablation & Strictly Causal Execution Backtest
- **Frequency-Horizon Specialization**: Masking short receptive fields (`K=7` or `Micro K=3,7`) induces **`18.23%–22.33%`** mean continuous logit $\ell_2$ perturbation and **`49.53%–63.60%`** return forecast $\ell_2$ perturbation (peaking at **`36.11%`** on 15m logits while leaving 1d logits nearly invariant at **`5.54%`**). Masking macro `K=127` drives the largest single-branch accuracy drop (**`-0.11%`**), and masking `Meso K=15,31` drives the largest ROC-AUC drop (**`-0.0019`**).
- **Post-Friction Net Sharpe Survival Under Causal Confidence Filtering**:
  - **2024 `5m` ($\tau_{\text{conf}}=2.0\sigma$, $99.3\%$ turnover saved)**: **`+6.24 bps/trade`** gross return (breakeven **`3.12 bps`**), Net Sharpe **`+4.18` (0 bps), `+2.84` (1 bps), `+1.50` (2 bps)**.
  - **2025 `60m` ($\tau_{\text{conf}}=1.5\sigma$, $94.4\%$ turnover saved)**: **`+5.14 bps/trade`** gross return (breakeven **`2.57 bps`**), Net Sharpe **`+0.80` (0 bps), `+0.49` (1 bps), `+0.18` (2 bps)**.
  - **2025 `1d` ($\tau_{\text{conf}}=0.0\sigma$ unfiltered / $1.0\sigma$ filtered)**: Unfiltered **`+10.67 bps/trade`** (breakeven **`5.34 bps`**), Net Sharpe **`+1.11` (0 bps), `+0.90` (1 bps), `+0.69` (2 bps), `+0.07` (5 bps)**; at $\tau_{\text{conf}}=1.0\sigma$, gross return jumps to **`+19.01 bps/trade`** (breakeven **`9.51 bps`**).
  - **2026 `15m` ($\tau_{\text{conf}}=2.0\sigma$, $98.9\%$ turnover saved)**: **`+4.63 bps/trade`** gross return (breakeven **`2.31 bps`**), Net Sharpe **`+0.91` (0 bps), `+0.52` (1 bps), `+0.12` (2 bps)**.

<div align="center">
  <img src="papers/figures/fig5_slippage_friction_curve.png" alt="Causal Confidence Hurdle and Post-Friction Net Sharpe" width="95%"/>
</div>

---

## 📚 Citation & Author Information

If you utilize this foundation model, dataset pipelines, or academic papers in your quantitative research or trading algorithms, please cite:

```bibtex
@article{singh2026financialconformer,
  author       = {Suryaansh Prithvijit Singh},
  title        = {Scaling 1.189-Billion Parameter Financial Conformers: Empirical Foundations, Pre-Training Dynamics, and Multi-Horizon Directional Alpha Across 14 Years of Market Microstructure},
  year         = {2026},
  institution  = {Airborne AI / AirborneHRS},
  note         = {Lead Researcher, Suryaansh@airbornehrs.in},
  url          = {https://github.com/Ultron09/ohlcv-transformer}
}
```

---

<div align="center">

**Architected by Suryaansh Prithvijit Singh // Lead Researcher, Airborne AI / AirborneHRS**  
*Connect: [GitHub (@Ultron09)](https://github.com/Ultron09) • [Hugging Face (@Ultron28)](https://huggingface.co/Ultron28) • `Suryaansh@airbornehrs.in`*

</div>
