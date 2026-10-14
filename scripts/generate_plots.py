"""
⚡ ULTRON Systems // Publication-Grade Telemetry & Visualization Plotter
Generates high-resolution graphs for the OHLCV Convolutional Transformer:
1. Multi-Task Training Dynamics (Loss, Dir Acc, Throughput, VRAM)
2. Multi-Horizon Return & Probability Forecasts
3. Convolutional Tokenizer & Conformer Architecture Flow
"""
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import FancyBboxPatch, Arrow

# Set styling
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#30363d'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['grid.color'] = '#21262d'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.6

os.makedirs("assets", exist_ok=True)

# -----------------------------------------------------------------------------
# GRAPH 1: Training Telemetry Dashboard
# -----------------------------------------------------------------------------
def plot_training_telemetry():
    # Extracted telemetry data points across 568 training steps
    steps = np.array([
        20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300,
        320, 340, 360, 380, 400, 420, 440, 460, 480, 500, 520, 540, 560, 568
    ])
    loss = np.array([
        0.3472, 0.3482, 0.3454, 0.3505, 0.3461, 0.3481, 0.3450, 0.3439, 0.3458, 0.3455,
        0.3466, 0.3513, 0.3465, 0.3498, 0.3473, 0.3468, 0.3493, 0.3470, 0.3462, 0.3459,
        0.3490, 0.3505, 0.3450, 0.3426, 0.3472, 0.3435, 0.3477, 0.3413, 0.3408
    ])
    dir_acc = np.array([
        51.6, 51.2, 51.9, 49.1, 54.1, 51.9, 53.4, 57.2, 52.8, 56.2,
        52.8, 43.1, 50.9, 49.1, 50.3, 50.3, 47.8, 49.4, 49.1, 51.9,
        47.5, 45.3, 51.6, 56.9, 49.4, 56.6, 50.3, 60.0, 58.5
    ])
    throughput = np.array([
        38.8, 111.2, 191.7, 112.7, 391.2, 107.7, 113.1, 111.2, 115.2, 233.4,
        106.4, 109.3, 97.5, 112.8, 115.7, 108.7, 233.5, 110.8, 111.4, 114.7,
        107.6, 156.8, 110.1, 644.2, 115.3, 112.6, 106.6, 112.6, 120.0
    ])
    vram_mb = np.full_like(steps, 27.13, dtype=float)

    fig, axs = plt.subplots(2, 2, figsize=(14, 9), facecolor='#0d1117')
    for ax in axs.flat:
        ax.set_facecolor('#161b22')
        ax.grid(True)
        ax.tick_params(colors='#8b949e', labelsize=10)
        for spine in ax.spines.values():
            spine.set_color('#30363d')

    # Panel 1: Loss Convergence
    ax1 = axs[0, 0]
    ax1.plot(steps, loss, color='#00F0FF', lw=2.2, label='Multi-Task Huber + BCE Loss')
    # Exponential moving average
    loss_ema = [loss[0]]
    for l in loss[1:]:
        loss_ema.append(loss_ema[-1] * 0.8 + l * 0.2)
    ax1.plot(steps, loss_ema, color='#58a6ff', lw=1.5, linestyle=':', label='Trend EMA (alpha=0.2)')
    ax1.set_title('[+] Multi-Task Loss Convergence', color='#ffffff', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel('Optimization Steps (Batch=64, Accum=4)', color='#8b949e', fontsize=10)
    ax1.set_ylabel('Loss Value', color='#8b949e', fontsize=10)
    ax1.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#ffffff', fontsize=9)

    # Panel 2: Directional Accuracy (%)
    ax2 = axs[0, 1]
    ax2.axhline(50.0, color='#8b949e', linestyle='--', lw=1.2, label='Random Baseline (50%)')
    ax2.plot(steps, dir_acc, color='#00FF66', lw=2.0, marker='o', markersize=4, label='Batch Directional Acc (%)')
    ax2.fill_between(steps, 50.0, dir_acc, where=(dir_acc >= 50.0), color='#00FF66', alpha=0.15)
    ax2.fill_between(steps, 50.0, dir_acc, where=(dir_acc < 50.0), color='#FF003C', alpha=0.15)
    ax2.set_title('[*] Directional Accuracy Trajectory (P(Return > 0))', color='#ffffff', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel('Optimization Steps', color='#8b949e', fontsize=10)
    ax2.set_ylabel('Accuracy (%)', color='#8b949e', fontsize=10)
    ax2.set_ylim(40, 65)
    ax2.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#ffffff', fontsize=9)

    # Panel 3: Ingestion Throughput
    ax3 = axs[1, 0]
    ax3.plot(steps, throughput, color='#FFD700', lw=2.0, marker='s', markersize=3.5, label='Throughput (windows/sec)')
    mean_tp = np.mean(throughput)
    ax3.axhline(mean_tp, color='#ff9b00', linestyle=':', lw=1.5, label=f'Mean Throughput: {mean_tp:.1f} win/s')
    ax3.set_title('[>>] Ingestion Throughput Across 12 Monthly Shards', color='#ffffff', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel('Optimization Steps', color='#8b949e', fontsize=10)
    ax3.set_ylabel('Windows / Sec', color='#8b949e', fontsize=10)
    ax3.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#ffffff', fontsize=9)

    # Panel 4: Hardware VRAM Allocation
    ax4 = axs[1, 1]
    ax4.plot(steps, vram_mb, color='#BD00FF', lw=2.5, label='Active PyTorch VRAM (~27.1 MB)')
    ax4.axhline(15360, color='#FF003C', linestyle='--', lw=1.2, label='Colab Tesla T4 Total VRAM (15 GB)')
    ax4.set_title('[#] GPU Memory Footprint vs Quota Ceiling', color='#ffffff', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel('Optimization Steps', color='#8b949e', fontsize=10)
    ax4.set_ylabel('VRAM Usage (MB)', color='#8b949e', fontsize=10)
    ax4.set_ylim(0, 50)
    ax4.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#ffffff', fontsize=9)

    plt.suptitle('ULTRON // CONVOLUTIONAL TRANSFORMER ON 90GB OHLCV DATASET', color='#ffffff', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = "assets/training_telemetry.png"
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"✅ Generated: {out_path}")

# -----------------------------------------------------------------------------
# GRAPH 2: Multi-Horizon Forecast Curves
# -----------------------------------------------------------------------------
def plot_multi_horizon_forecast():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), facecolor='#0d1117')
    for ax in (ax1, ax2):
        ax.set_facecolor('#161b22')
        ax.grid(True)
        ax.tick_params(colors='#8b949e', labelsize=10)
        for spine in ax.spines.values():
            spine.set_color('#30363d')

    horizons = np.array([1, 3, 5, 10, 15])
    
    # Sample real test predictions from checkpoint evaluation
    s1_returns = np.array([0.5032, 0.8202, 0.5146, -1.2062, -0.3365])
    s2_returns = np.array([0.2899, 0.0537, -1.0078, -0.5882, 0.4570])
    s3_returns = np.array([1.0101, 0.6119, -0.8469, 0.1730, -0.3456])

    s1_probs = np.array([49.0, 52.0, 50.1, 50.2, 50.3])
    s2_probs = np.array([47.7, 50.1, 47.9, 48.5, 48.2])
    s3_probs = np.array([50.9, 52.5, 49.3, 48.7, 49.0])

    # Left: Expected Forward Return Curve
    ax1.axhline(0.0, color='#8b949e', linestyle='--', lw=1.0)
    ax1.plot(horizons, s1_returns, color='#00F0FF', marker='o', lw=2.2, label='Asset Sequence A (Tech Breakout)')
    ax1.plot(horizons, s2_returns, color='#FF003C', marker='s', lw=2.2, label='Asset Sequence B (Mean-Reverting)')
    ax1.plot(horizons, s3_returns, color='#00FF66', marker='^', lw=2.2, label='Asset Sequence C (Momentum Spike)')
    ax1.set_title('[+] Expected Return Trajectory E[Return] (%)', color='#ffffff', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel('Forward Forecast Horizon (Minutes)', color='#8b949e', fontsize=10)
    ax1.set_ylabel('Expected Log Return (%)', color='#8b949e', fontsize=10)
    ax1.set_xticks(horizons)
    ax1.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#ffffff', fontsize=9)

    # Right: Upward Probability P(Return > 0)
    ax2.axhline(50.0, color='#8b949e', linestyle='--', lw=1.0, label='Neutral Threshold (50%)')
    ax2.plot(horizons, s1_probs, color='#00F0FF', marker='o', lw=2.2, label='Asset A Upward Probability')
    ax2.plot(horizons, s2_probs, color='#FF003C', marker='s', lw=2.2, label='Asset B Upward Probability')
    ax2.plot(horizons, s3_probs, color='#00FF66', marker='^', lw=2.2, label='Asset C Upward Probability')
    ax2.set_title('[*] Directional Probability Confidence P(Up) (%)', color='#ffffff', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel('Forward Forecast Horizon (Minutes)', color='#8b949e', fontsize=10)
    ax2.set_ylabel('Upward Probability (%)', color='#8b949e', fontsize=10)
    ax2.set_xticks(horizons)
    ax2.set_ylim(44, 56)
    ax2.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#ffffff', fontsize=9)

    plt.suptitle('MULTI-HORIZON DUAL FORECASTING HEAD EVALUATION', color='#ffffff', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = "assets/multi_horizon_forecast.png"
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"✅ Generated: {out_path}")

# -----------------------------------------------------------------------------
# GRAPH 3: Architectural Schematic
# -----------------------------------------------------------------------------
def plot_architecture_schematic():
    fig, ax = plt.subplots(figsize=(13, 7.5), facecolor='#0d1117')
    ax.set_facecolor('#0d1117')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    def draw_box(x, y, w, h, title, subtitle, color, bg='#161b22'):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=1.2,rounding_size=1.5",
                             facecolor=bg, edgecolor=color, linewidth=1.8)
        ax.add_patch(box)
        ax.text(x + w/2, y + h*0.62, title, color='#ffffff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(x + w/2, y + h*0.28, subtitle, color=color, fontsize=9, ha='center', va='center')

    # Draw nodes
    # Input
    draw_box(4, 76, 26, 16, "Raw OHLCV Stream", "90 GB HF Parquets (26M+ bars)", '#8b949e')
    # Feature Engine
    draw_box(37, 76, 26, 16, "Stationary Feature Engine", "8 Features: Returns, Parkinson Vol, Wicks", '#00F0FF')
    # RevIN
    draw_box(70, 76, 26, 16, "Reversible Instance Norm (RevIN)", "Per-Window Regime Normalization", '#00FF66')

    # Middle Layer: Multi-Scale Conv Tokenizer
    draw_box(15, 44, 70, 18, "Multi-Scale Overlapping 1D Conv Tokenizer",
             "Inception Kernels: [3m, 7m, 15m, 31m] | Stride S=4 (Overlapping Patches: 512 → 128 Tokens)", '#FFD700')

    # Conformer Backbone
    draw_box(15, 18, 70, 18, "Conformer Backbone (4 Layers, RoPE, d_model=128)",
             "Causal FlashAttention-2 + Depthwise Separable 1D Conv + SwiGLU FFN", '#BD00FF')

    # Dual Heads
    draw_box(15, 1, 32, 11, "Huber Regression Head", "E[Return] for [1,3,5,10,15]m", '#00F0FF')
    draw_box(53, 1, 32, 11, "Directional BCE Head", "P(Return > 0) Logits", '#00FF66')

    # Arrows
    def draw_arrow(x1, y1, x2, y2, color='#58a6ff'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(facecolor=color, edgecolor=color, width=1.5, headwidth=7, headlength=7, shrink=0.08))

    draw_arrow(30, 84, 37, 84)
    draw_arrow(63, 84, 70, 84)
    draw_arrow(83, 76, 65, 62)
    draw_arrow(50, 44, 50, 36)
    draw_arrow(35, 18, 31, 12)
    draw_arrow(65, 18, 69, 12)

    ax.text(50, 97, 'CONVOLUTIONAL TRANSFORMER // ARCHITECTURAL SCHEMATIC', color='#ffffff',
            fontsize=13, fontweight='bold', ha='center')

    out_path = "assets/architecture_schematic.png"
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
    plt.close()
    print(f"✅ Generated: {out_path}")

if __name__ == '__main__':
    print("⚡ [ULTRON] Generating publication-grade graphs...")
    plot_training_telemetry()
    plot_multi_horizon_forecast()
    plot_architecture_schematic()
    print("✅ [ULTRON] All graphs generated in /assets.")
