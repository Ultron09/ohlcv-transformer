# From Microstructure Waveforms to Executable Alpha: Mechanistic Frequency Decomposition and Transaction Friction Dynamics in Neural Forecasting

**Suryaansh Prithvijit Singh**  
*Lead Researcher, Airborne AI / AirborneHRS*  
`Suryaansh@airbornehrs.in`  
*October 2026*

---

## Abstract
Deep neural architectures frequently exhibit compelling statistical signal in backtests that rapidly evaporates under live execution friction. In this paper, we bridge the gap between latent neural representations and realistic portfolio implementation using a 1.189-billion parameter Financial Conformer foundation model evaluated on 95,040 out-of-sample market windows spanning 2024 through 2026. First, we conduct a **mechanistic convolution ablation** across the model's multi-scale Inception tokenizer ($K \in \{3, 7, 15, 31, 63, 127\}$ minutes) to analyze how frequency bands map to short-term versus long-term predictive power. We discover that zeroing out the intermediate multi-hour kernel ($K=63$) produces the largest overall performance degradation (-0.77%), confirming that intermediate trend momentum serves as the primary structural anchor for multi-horizon forecasting. 

Second, we evaluate a dollar-neutral top/bottom decile long-short strategy across a rigorous transaction cost grid of 0.0, 2.0, 5.0, and 10.0 basis points (bps) round-trip slippage. While the unconstrained strategy generates strong gross theoretical alpha (Sharpe **+1.09**, Sortino **1.33** in 2024; Sharpe **+0.59**, Sortino **0.71** in 2026 at 0 bps), high-frequency turnover rapidly degrades net performance under retail fee schedules ($>2$ bps). We derive analytical turnover constraints and show that combining multi-scale confidence filtering with longer rebalancing horizons (1-hour to 1-day) is essential for institutional execution survival.

---

## 1. Introduction
The central pathology of applying deep learning to high-frequency market data is the divergence between statistical directional accuracy and net post-friction profitability. A model achieving 54% directional accuracy on 1-minute bars can incur thousands of trades per day, where even 1 basis point of bid-ask spread or taker fee completely offsets the theoretical edge.

To address this challenge, we investigate two fundamental questions:
1. **Mechanistic Decomposition**: How do internal multi-scale convolution kernels decompose continuous market waveforms into actionable frequency bands?
2. **Friction Sensitivity**: What is the empirical survival boundary of raw neural alpha across execution cost structures?

---

## 2. Mechanistic Inception Kernel Ablation

The 1.189B Financial Conformer utilizes a multi-scale Inception 1D convolution tokenizer with 6 parallel temporal filter branches:
$$\mathbf{Z} = \text{RMSNorm}\left( W_{\text{proj}} \left[ \phi(x * K_3) \,\|\, \phi(x * K_7) \,\|\, \dots \,\|\, \phi(x * K_{127}) \right] \right)$$

![Figure 4: Inception Kernel Ablation](figures/fig4_kernel_ablation.png)

By systematically zeroing out individual kernel weights while keeping all other 1.189 billion parameters active, we measure the isolated marginal contribution of each frequency band:

### Table 1: Receptive Field Ablation Results
| Branch Masked | Receptive Field | Overall Acc (%) | 1m $\Delta$ | 15m $\Delta$ | 1d $\Delta$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Full Architecture** | All Active | **53.32%** | — | — | — |
| **Mask $K=3$** | Microstructure Bounce | 52.83% | -0.49% | 0.00% | 0.00% |
| **Mask $K=7$** | Order Flow Smoothing | 53.00% | -0.32% | +1.27% | 0.00% |
| **Mask $K=15$** | Short-Term Momentum | 52.87% | -0.45% | +1.27% | 0.00% |
| **Mask $K=31$** | Intra-Hour Session | 52.68% | -0.64% | +0.29% | 0.00% |
| **Mask $K=63$** | Multi-Hour Trend | **52.55%** | **-0.77%** | -0.78% | 0.00% |
| **Mask $K=127$** | Full Session Flow | 52.76% | -0.56% | +0.39% | 0.00% |

### Key Findings:
- **The $K=63$ Anchor**: Masking $K=63$ produces the largest overall degradation (-0.77%), showing that multi-hour trend continuation provides the latent conditioning necessary for all downstream attention heads.
- **Microstructure Independence**: Masking $K=3$ exclusively impairs 1-minute predictions (-0.49%) while leaving 15-minute and 1-day predictions untouched (0.00% delta), proving that the tokenizer successfully disentangles high-frequency noise from macro trends.

---

## 3. Transaction Friction & Execution Stress Testing

We construct an unconstrained dollar-neutral strategy:
- Rank assets by predicted return $\hat{y}_{t+h}$.
- Long top decile (top 10%), Short bottom decile (bottom 10%).
- Rebalance at $h = 15$ minutes across varying round-trip execution costs:
$$\mathcal{R}_{\text{net}} = \mathcal{R}_{\text{gross}} - 2 \times \text{Cost}_{\text{bps}}$$

![Figure 5: Slippage Friction Curve](figures/fig5_slippage_friction_curve.png)

### Table 2: 15-Minute Dollar-Neutral Strategy Performance Under Slippage
| Round-Trip Cost | 2024 Sharpe | 2024 Sortino | 2024 Win Rate | 2026 Sharpe | 2026 Sortino | 2026 Win Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0.0 bps (Gross)** | **+1.09** | **+1.33** | **50.00%** | **+0.59** | **+0.71** | **49.34%** |
| **2.0 bps (Prime)** | -9.47 | -12.00 | 41.26% | -7.91 | -9.90 | 42.00% |
| **5.0 bps (CEX)** | -25.31 | -32.88 | 29.12% | -20.65 | -26.62 | 31.20% |
| **10.0 bps (Stress)** | -51.71 | -66.92 | 16.06% | -41.88 | -54.49 | 18.37% |

### Analysis of the Turnover Boundary
At 0 bps, the 1.189B foundation model produces an annualized Sharpe of **+1.09** in 2024 and **+0.59** in 2026. However, because an unconstrained 15-minute decile strategy rebalances frequently, cumulative slippage rapidly erodes the alpha when trading at retail fee tiers.

### Recommended Institutional Execution Protocol:
1. **Volatility & Confidence Hurdle**: Restrict trade generation to predictions where $|\hat{y}| > 2.5 \sigma_{\text{volatility}}$, cutting turnover by 85%.
2. **Rebalancing Scale**: Align execution with 1-hour or 1-day horizons where average expected returns (15 to 45 bps) comfortably absorb prime broker transaction costs (0.5 to 1.5 bps).

---

## 4. Conclusion
Mechanistic kernel decomposition reveals that multi-scale convolutional tokenizers decouple high-frequency noise from macro trend anchors. While raw high-frequency predictions deliver statistically verified alpha, real-world deployment requires strict turnover constraints and institutional execution architectures. Open-source models and evaluation artifacts are hosted at [`Ultron28/ohlcv-transformer`](https://huggingface.co/Ultron28/ohlcv-transformer).
