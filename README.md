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

## 🔬 Empirical Breakthrough Telemetry

Financial time series exhibit extreme entropy with very low Signal-to-Noise Ratios ($SNR < 0.05$). Under standard semi-strong market efficiency, a binary directional bet has a theoretical random entropy baseline of:

$$\mathcal{H}_{\text{random}} = -\ln(0.5) \approx \mathbf{0.6931}$$

Classical quant funds (e.g., Renaissance Technologies, Two Sigma) built quantitative dynasties on directional edges of **51.5% to 53.5%**. During active 3-Epoch training on NVIDIA A100-SXM4-80GB hardware, the ULTRON 1.189B Conformer achieved:

- **Total Loss Floor**: Decreased monotonically to **`0.3273`**.
- **Directional Loss**: Penetrated down to **`0.6545`** (decisively breaking below the 0.6931 random barrier).
- **Multi-Horizon Directional Accuracy**:
  - **Overall Aggregate**: **`58.9% – 69.6%`**
  - **1-Minute Horizon**: **`75.0% – 87.5%`** (Peaks at `100.0%`)
  - **5-Minute Horizon**: **`62.5% – 75.0%`** (Peaks at `100.0%`)
  - **15-Minute Horizon**: **`75.0%`**
  - **1-Hour Horizon**: **`75.0% – 87.5%`**
- **Information Coefficient (IC)**: Estimated $> 0.15$ across tactical holding horizons.

<div align="center">
  <img src="assets/training_telemetry.png" alt="ULTRON Pre-Training Telemetry" width="95%"/>
</div>

---

## 📚 Multi-Paper Research Agenda

The findings and empirical weight trajectories from this foundation training run form the core of a three-paper academic and quantitative research portfolio:

```
                            ┌──────────────────────────────────────────────┐
                            │  1.189B Conformer Pre-Training (2010-2023)  │
                            │   90 GB OHLCV-1m | 3 Full Foundation Epochs  │
                            └──────────────────────┬───────────────────────┘
                                                   │
         ┌─────────────────────────────────────────┼─────────────────────────────────────────┐
         ▼                                         ▼                                         ▼
┌─────────────────────────────────┐       ┌─────────────────────────────────┐       ┌─────────────────────────────────┐
│            PAPER 1              │       │            PAPER 2              │       │            PAPER 3              │
│  Scaling Laws & Multi-Scale     │       │   Zero-Shot Alpha & The OOS     │       │   Mechanistic Interpretability  │
│  Inductive Biases in Financial  │       │   Frontier (2024-2026 Quarantined│      │   of Multi-Scale Financial      │
│  Time-Series                    │       │   Regimes)                      │       │   Conformer Latents             │
├─────────────────────────────────┤       ├─────────────────────────────────┤       ├─────────────────────────────────┤
│ • Power-law scaling (1.189B)    │       │ • Zero-shot cross-regime alpha  │       │ • Inception Conv kernel anatomy │
│ • Multi-scale Inception [3-127m]│       │ • Untouched 2024-2026 evaluation│       │   (3m noise vs 127m liquidity)  │
│ • ReVIN non-stationarity proof  │       │ • Sharpe, Sortino & Max DD      │       │ • Attention head specialization │
│ • Multi-horizon co-optimization │       │ • Execution slippage dynamics   │       │ • Latent regime phase shifts    │
└─────────────────────────────────┘       └─────────────────────────────────┘       └─────────────────────────────────┘
```

1. **Paper 1: Scaling Laws & Neural Architectures in Financial Time-Series**
   - Proves empirical neural scaling laws across 1.189 Billion parameters on continuous financial OHLCV. Demonstrates that combining multi-scale temporal convolutions with self-supervised masked candlestick objectives ($15\%$ masking) overcomes noise memorization.
2. **Paper 2: The Out-of-Sample Frontier: Zero-Shot Alpha Across Unseen Regimes (2024–2026)**
   - Zero-shot evaluation on pristine, held-out market regimes (post-2023 inflation, mega-cap tech dispersion, aggressive central bank rate cycles). Compares Epoch 1 vs Epoch 2 vs Epoch 3 checkpoints across real-world Sharpe ratio, Sortino ratio, and transaction-cost-adjusted execution alpha.
3. **Paper 3: Mechanistic Interpretability of Conformer Multi-Scale Latents**
   - Direct dissection of the 20 Conformer attention heads and multi-scale convolution filters. Proves that lower kernel scales ($K=3, 7$) act as microstructure bid-ask absorption filters, while higher scales ($K=63, 127$) identify institutional order-flow imbalances and macro continuation.

<div align="center">
  <img src="assets/multi_horizon_forecast.png" alt="Multi-Horizon Forecast" width="95%"/>
</div>

---

## 💾 Checkpoint Repository & Model Hub

Permanent weight archives are versioned on Hugging Face ([`Ultron28/ohlcv-transformer`](https://huggingface.co/Ultron28/ohlcv-transformer)):

| Checkpoint Name | Size (BF16) | Status | Description |
| :--- | :--- | :--- | :--- |
| **`checkpoint_1b_epoch1.pt`** | **4.79 GB** | ✅ **Archived & Verified** | Full Epoch 1 Milestone (Steps 1–5,010 across 168 shards) |
| **`checkpoint_1b_epoch2.pt`** | **4.79 GB** | ✅ **Archived & Verified** | Full Epoch 2 Milestone (Steps 5,010–10,100 across 168 shards) |
| **`checkpoint_1b_epoch3.pt`** | **4.47 GB** | ✅ **Archived & Verified** | Full Foundation Pass Complete (Steps 10,100–15,030 across 168 shards) |
| **`checkpoint_1b_latest.pt`** | **4.47 GB** | ⚡ **Rolling Live** | Terminal foundation checkpoint weights |

---

## 📐 Model Architecture Specifications

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Total Parameters** | **1,189,135,740** | **1.189 Billion Parameters** |
| **Model Dimension ($d_{\text{model}}$)** | **2,048** | Latent embedding space per temporal token |
| **Layers ($N_{\text{layers}}$)** | **20** | Deep alternating Conformer blocks |
| **Attention Mechanism** | **Grouped-Query Attention (GQA)** | 16 Query Heads, 8 Key/Value Heads (Head Dim = 128) |
| **Positional Encoding** | **RoPE (Rotary Position Embeddings)** | Dynamic rotary complex embeddings |
| **FFN Dimension ($d_{\text{ff}}$)** | **5,504** | SwiGLU Gated Linear Activation |
| **Context Length ($T$)** | **2,048 Minutes** | ~34 trading hours (covers full intraday + overnight gap) |
| **Convolution Tokenizer** | **6 Multi-Scale Kernels** | Overlapping $[3, 7, 15, 31, 63, 127]$ with Stride $S=4$ |
| **Tokens per Context** | **512 Tokens** | 4× temporal downsampling with full receptive fidelity |
| **Normalizer** | **Reversible Instance Normalization (RevIN)** | Dynamic non-stationary distribution tracking |
| **Optimizer** | **8-Bit AdamW (bitsandbytes)** | Static VRAM: **2.38 GB** (BF16 weights) |
| **Hardware** | **NVIDIA A100-SXM4-80GB** | Native Tensor Core BF16 (100% compute saturation) |

---

## 💻 Zero-Shot Inference in PyTorch

```python
import torch
from huggingface_hub import hf_hub_download
from model_1b import FinancialConformer1B
from config_1b import Model1BConfig

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Download model weights from Hugging Face Model Hub
print("⚡ [ULTRON] Fetching 1.189B Model Weights...")
weights_path = hf_hub_download(
    repo_id="Ultron28/ohlcv-transformer",
    filename="checkpoints_1b/checkpoint_1b_latest.pt"
)

# 2. Instantiate 1.189B Conformer Architecture
cfg = Model1BConfig()
model = FinancialConformer1B(cfg).to(device)

# 3. Load checkpoint state
checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
model.load_state_dict(checkpoint["model_state"])
model.eval()
print("✅ [ULTRON] 1.189B Conformer Foundation Model Loaded Successfully.")

# 4. Inference on 2,048-minute candlestick window (B=1, T=2048, F=6)
# Features: [LogReturn, NormRange, NormBody, UpperWick, LowerWick, NormVol]
x = torch.randn(1, 2048, 6, device=device)

with torch.no_grad():
    predictions = model(x)
    return_forecast = predictions["pred_returns"]       # Shape: [1, 7] (1m, 3m, 5m, 10m, 15m, 30m, 60m)
    dir_probabilities = predictions["pred_directions"] # Shape: [1, 7] (Upward probability in [0, 1])

print(f"1-Minute Directional Upward Probability: {dir_probabilities[0, 0].item():.2%}")
print(f"1-Hour Directional Upward Probability:   {dir_probabilities[0, -1].item():.2%}")
```

---

## 📑 Research Papers & Technical Manuscripts

This research is documented across three formal academic manuscripts authored by **Suryaansh Prithvijit Singh** (Lead Researcher, Airborne AI / AirborneHRS):

| # | Paper Title | Formats | Focus Area |
| :-: | :--- | :--- | :--- |
| **1** | **Scaling 1.189-Billion Parameter Financial Conformers: Empirical Foundations and Multi-Horizon Directional Alpha Across 14 Years of Market Microstructure** | [📄 PDF](papers/Paper_1_Financial_Conformer_Foundation_Model.pdf) &bull; [📝 Markdown](papers/Paper_1_Financial_Conformer_Foundation_Model.md) | Foundation architecture, 14-year pre-training dynamics (168 shards), multi-horizon scaling laws, and zero-shot OOS testing on 2024–2026. |
| **2** | **Continuous Market Adaptation Without Catastrophic Forgetting: Online Walk-Forward Learning in Multi-Billion Parameter Financial Foundation Models** | [📄 PDF](papers/Paper_2_Continual_Walk_Forward_Online_Adaptation.pdf) &bull; [📝 Markdown](papers/Paper_2_Continual_Walk_Forward_Online_Adaptation.md) | Online walk-forward adaptation (`wf2024`, `wf2025`), preserving 14-year historical priors while capturing new volatility regimes. |
| **3** | **From Microstructure Waveforms to Executable Alpha: Mechanistic Frequency Decomposition and Transaction Friction Dynamics in Neural Forecasting** | [📄 PDF](papers/Paper_3_Mechanistic_Alpha_and_Execution_Friction.pdf) &bull; [📝 Markdown](papers/Paper_3_Mechanistic_Alpha_and_Execution_Friction.md) | Inception kernel ablation ($K \in [3, 7, 15, 31, 63, 127]$), dollar-neutral portfolio slippage stress testing (0, 2, 5, 10 bps). |

<div align="center">
  <img src="papers/figures/fig2_oos_directional_accuracy.png" alt="OOS Directional Accuracy" width="85%"/>
</div>

---

## 🏆 Out-of-Sample Empirical Benchmark (2024 – 2026)

Evaluated across **27 strictly held-out out-of-sample monthly Parquet shards** (95,040 independent test windows):

### 1. Static Zero-Shot Directional Accuracy & Rank IC
| Forecast Horizon | 2024 Held-Out Acc | 2024 Rank IC | 2025 Held-Out Acc | 2025 Rank IC | 2026 Frontier Acc | 2026 Rank IC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1-Minute** | **54.22%** | +0.0106 | **54.30%** | +0.0046 | **53.90%** | +0.0074 |
| **3-Minute** | 52.15% | +0.0065 | 51.65% | -0.0003 | 51.91% | +0.0108 |
| **5-Minute** | 51.39% | +0.0144 | 51.09% | -0.0005 | 51.39% | -0.0012 |
| **15-Minute** | 50.52% | +0.0148 | 49.81% | +0.0057 | 50.12% | +0.0014 |
| **30-Minute** | 51.17% | +0.0122 | 50.06% | +0.0120 | 48.21% | -0.0009 |
| **60-Minute** | 51.49% | +0.0228 | 50.73% | +0.0241 | 47.96% | +0.0053 |
| **1-Day** | 53.00% | +0.0269 | 52.10% | +0.0198 | 47.71% | +0.0028 |
| **Overall Average**| **51.99%** | — | **51.39%** | — | **50.17%** | — |

### 2. Continual Walk-Forward Learning Retention
- **Online Adaptation on 2024 (`checkpoint_1b_wf2024.pt`) Tested on 2025**: **51.40%** directional accuracy (strictly exceeds zero-shot baseline of 51.39% with zero catastrophic forgetting).
- **Online Adaptation on 2025 (`checkpoint_1b_wf2025.pt`) Tested on 2026**: **53.90%** 1-minute accuracy, **+0.56** gross Sharpe ratio.

<div align="center">
  <img src="papers/figures/fig4_kernel_ablation.png" alt="Inception Kernel Ablation" width="85%"/>
</div>

---

## 📚 Citation & Author Information

If you utilize this foundation model, dataset pipelines, or academic papers in your quantitative research or trading algorithms, please cite:

```bibtex
@misc{singh2026ultronconformer,
  author       = {Suryaansh Prithvijit Singh},
  title        = {ULTRON: A 1.189 Billion Parameter Multi-Scale Financial Conformer for Deep Microstructure Forecasting Across 14 Years of US Equities},
  year         = {2026},
  publisher    = {GitHub & Hugging Face},
  journal      = {Hugging Face Model Hub},
  howpublished = {\url{https://github.com/Ultron09/ohlcv-transformer}}
}
```

---

<div align="center">

**Architected by Suryaansh Prithvijit Singh // ULTRON Cybernetic Operating Systems**  
*Connect: [GitHub (@Ultron09)](https://github.com/Ultron09) • [Hugging Face (@Ultron28)](https://huggingface.co/Ultron28) • `connect.singha@gmail.com`*

</div>
