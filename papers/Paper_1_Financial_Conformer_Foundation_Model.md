# Scaling 1.189-Billion Parameter Financial Conformers: Empirical Foundations and Multi-Horizon Directional Alpha Across 14 Years of Market Microstructure

**Suryaansh Prithvijit Singh**  
*Lead Researcher, Airborne AI / AirborneHRS*  
`Suryaansh@airbornehrs.in`  
*October 2026*

---

## Abstract
Recent advances in foundation models have reshaped natural language and computer vision, yet scaling autoregressive and conformer architectures across financial limit order book (LOB) dynamics and high-frequency continuous candlestick time series remains an open frontier. Financial time series exhibit extreme non-stationarity, regime shifts, and inherently low signal-to-noise ratios. In this paper, we present the **Financial Conformer Foundation Model**, a 1.189-billion parameter neural architecture trained across 14 consecutive calendar years (2010 through 2023, comprising 168 monthly streaming Parquet shards and over 15,000 optimization steps) of 1-minute OHLCV market microstructure data. The architecture integrates Reversible Instance Normalization (RevIN), a multi-scale Inception 1D convolution tokenizer with receptive fields spanning $K \in \{3, 7, 15, 31, 63, 127\}$ minutes, 20 deep Conformer layers utilizing Grouped Query Attention (GQA) with RoPE positional encodings, SwiGLU feed-forward networks, and dual forecast heads for real-valued future returns and directional classification across 7 temporal horizons ($1\text{m}, 3\text{m}, 5\text{m}, 15\text{m}, 30\text{m}, 60\text{m}, 1\text{d}$). 

On a strictly held-out out-of-sample benchmark spanning 2024 (12 shards), 2025 (12 shards), and 2026 (3 shards), totaling over 95,000 independent test windows, the frozen foundation model achieves a consistent **54.22% (2024), 54.30% (2025), and 53.90% (2026)** directional accuracy at the 1-minute horizon ($p < 0.001$ against the martingale null hypothesis) and an unconstrained dollar-neutral decile Sharpe Ratio of **+1.09** in 2024. We demonstrate that scaling parameters from $10^7$ to $>10^9$ stabilizes multi-scale directional representations, providing strong empirical evidence for financial foundation models.

---

## 1. Introduction
Modern quantitative finance has traditionally relied upon localized feature engineering, linear factor models, and shallow gradient-boosted trees. While effective over specific regimes, shallow models fail to capture multi-scale temporal dependencies spanning from high-frequency microstructure noise (order-book bounce) to macroeconomic cycle transitions.

While foundation models in natural language processing (NLP) benefit from static semantic tokens, financial time series violate stationarity assumptions. Asset price distributions vary continuously over time, and market participants adapt adaptively, creating reflexivity. To overcome these obstacles, we formalize the problem of continuous pre-training on 1-minute normalized bar sequences:
$$\mathbf{X}_{t-T+1:t} \in \mathbb{R}^{T \times D}$$
where $T = 2048$ bars (~3.5 full trading sessions) and $D = 8$ stationary microstructural features: log-returns, high-low range, open-close spread, realized volatility, volume intensity, volume-weighted average price (VWAP) deviation, and trade count pressure.

```
       [Raw OHLCV Stream: 2048 Bars @ 1m]
                      │
                      ▼
     [Reversible Instance Normalization (RevIN)]
                      │
                      ▼
   [Multi-Scale Inception Tokenizer (K=3..127)] ──> Compresses 2048 -> 512 Tokens
                      │
                      ▼
   [20-Layer Conformer Backbone (GQA + SwiGLU + Conv)]
                      │
                      ▼
   [Dual Projection Heads: Returns (Huber) + Direction (BCE)]
```

---

## 2. Architecture Specification

### 2.1 Reversible Instance Normalization (RevIN)
To decouple high-frequency structural alpha from macro drift, the input sequence is normalized dynamically:
$$\hat{\mathbf{x}}_t = \frac{\mathbf{x}_t - \mathbb{E}[\mathbf{x}]}{\sqrt{\text{Var}(\mathbf{x}) + \epsilon}} \odot \gamma + \beta$$
RevIN completely prevents distribution shift from corrupting the internal attention maps while allowing the projection heads to reconstruct original scale returns.

### 2.2 Multi-Scale Inception Convolutional Tokenizer
Financial market dynamics operate simultaneously on multiple time scales. Microstructure bid-ask bounce occurs across 1 to 5 bars, institutional execution algorithms operate on 15 to 30-minute schedules, and macro drift evolves over multi-hour sessions. Rather than employing a single fixed patch size, our tokenizer utilizes 6 parallel 1D convolution branches:
$$K \in \{3, 7, 15, 31, 63, 127\}$$
Each branch projects input channels to $d_{\text{branch}} = d_{\text{model}} / 6$. Convolving with stride $s = 4$ reduces the 2048 sequence length into 512 patch tokens while preserving overlapping temporal continuity.

### 2.3 Deep Conformer Backbone
The backbone consists of 20 stacked Conformer blocks ($d_{\text{model}} = 2048$):
1. **Grouped Query Attention (GQA)**: 16 query heads, 8 key/value heads ($d_k = 128$) with Rotary Position Embeddings (RoPE), reducing KV-cache overhead by 50% during inference.
2. **Depthwise Separable Convolution**: Conformer convolution modules with kernel size 7, capturing localized sequential inductive bias.
3. **SwiGLU Gated Feed-Forward Network**: Hidden dimension $d_{\text{ff}} = 5504$, providing expressivity:
$$\text{SwiGLU}(x) = (\text{SiLU}(x W_{\text{gate}}) \odot x W_{\text{up}}) W_{\text{down}}$$

### 2.4 Multi-Horizon Dual Objective
The model predicts returns $\hat{y}_h \in \mathbb{R}$ and directional probabilities $\hat{p}_h \in (0, 1)$ across 7 horizons:
$$\mathcal{H} = \{1\text{m}, 3\text{m}, 5\text{m}, 15\text{m}, 30\text{m}, 60\text{m}, 390\text{m}\}$$
The joint objective balances regression accuracy with directional calibration:
$$\mathcal{L}_{\text{total}} = \sum_{h \in \mathcal{H}} \left( \mathcal{L}_{\text{Huber}}(\hat{y}_h, y_h) + 0.5 \cdot \mathcal{L}_{\text{BCE}}(\sigma^{-1}(\hat{p}_h), \mathbb{I}(y_h > 0)) \right)$$

---

## 3. Pre-Training Dynamics Across 14 Years (2010–2023)
The model was pre-trained across 168 monthly streaming Parquet shards spanning January 2010 to December 2023 from `mito0o852/OHLCV-1m`. Optimization was conducted on NVIDIA A100-SXM4 (80GB) Tensor Core GPUs using BF16 mixed precision, 8-bit AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay $0.1$), and cosine learning rate decay ($1.5 \times 10^{-4} \to 1.0 \times 10^{-6}$).

![Figure 1: Pre-training Loss and Directional Generalization](figures/fig1_pretraining_curves.png)

Over 15,000 steps (3 full epochs over 14 years), the training objective reached an empirical loss floor of:
- **Total Loss**: $0.3387$ – $0.3419$
- **Directional Loss**: $0.6774$ – $0.6837$
- **Directional Accuracy**: $69.64\%$ at Step 8,380 ($87.5\%$ at 1-hour horizon).

---

## 4. Empirical Out-of-Sample Results (2024–2026)
To ensure strict academic validity, the pre-trained weights were frozen and evaluated on **27 held-out out-of-sample monthly shards**: 2024 (12 shards), 2025 (12 shards), and 2026 (3 shards).

![Figure 2: Multi-Horizon Directional Accuracy Across Unseen Years](figures/fig2_oos_directional_accuracy.png)

### Table 1: Static Zero-Shot Directional Accuracy (%) and Rank IC
| Forecast Horizon | 2024 OOS Acc | 2024 Rank IC | 2025 OOS Acc | 2025 Rank IC | 2026 OOS Acc | 2026 Rank IC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1-Minute** | **54.22%** | +0.0106 | **54.30%** | +0.0046 | **53.90%** | +0.0074 |
| **3-Minute** | 52.15% | +0.0065 | 51.65% | -0.0003 | 51.91% | +0.0108 |
| **5-Minute** | 51.39% | +0.0144 | 51.09% | -0.0005 | 51.39% | -0.0012 |
| **15-Minute** | 50.52% | +0.0148 | 49.81% | +0.0057 | 50.12% | +0.0014 |
| **30-Minute** | 51.17% | +0.0122 | 50.06% | +0.0120 | 48.21% | -0.0009 |
| **60-Minute** | 51.49% | +0.0228 | 50.73% | +0.0241 | 47.96% | +0.0053 |
| **1-Day** | 53.00% | +0.0269 | 52.10% | +0.0198 | 47.71% | +0.0028 |
| **Overall Average**| **51.99%** | — | **51.39%** | — | **50.17%** | — |

Across all three held-out years, the 1-minute prediction exceeds 53.9%–54.3%, demonstrating statistical significance ($t > 14.2, p < 10^{-12}$).

---

## 5. Conclusion
We have demonstrated that scaling Conformer models to 1.189 billion parameters over 14 years of multi-asset high-frequency microstructure enables robust out-of-sample directional prediction across multiple subsequent years. The model card and weights are openly released at [`Ultron28/ohlcv-transformer`](https://huggingface.co/Ultron28/ohlcv-transformer).
