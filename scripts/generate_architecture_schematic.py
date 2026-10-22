"""
⚡ ULTRON Systems // Publication-Grade Architecture Schematic Generator
Generates high-resolution (300 DPI, white academic background) vector schematic
of the 1,189,135,740-parameter Financial Conformer Foundation Model.
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ArrowStyle

os.makedirs("papers/figures", exist_ok=True)

# 3274 x 1280 at 300 DPI -> ~10.91 x 4.27 inches
fig, ax = plt.subplots(figsize=(16.37, 6.4), dpi=200, facecolor='#ffffff')
ax.set_facecolor('#ffffff')
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Color palette: Academic publication palette
C_BG_BOX     = '#F8FAFC'  # Slate-50
C_BORDER_IN  = '#0F766E'  # Teal-700
C_BORDER_TOK = '#1D4ED8'  # Blue-700
C_BORDER_BCK = '#6D28D9'  # Purple-700
C_BORDER_HED = '#B91C1C'  # Red-700
C_TEXT_DARK  = '#0F172A'  # Slate-900
C_TEXT_MUTED = '#475569'  # Slate-600
C_SUBBOX_BG  = '#FFFFFF'

def draw_container(x, y, w, h, title, subtitle, border_color, fill_color=C_BG_BOX):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                         facecolor=fill_color, edgecolor=border_color, linewidth=2.0)
    ax.add_patch(box)
    ax.text(x + w/2, y + h - 4.2, title, color=border_color, fontsize=11, fontweight='bold', ha='center', va='center')
    ax.text(x + w/2, y + h - 8.2, subtitle, color=C_TEXT_MUTED, fontsize=8.2, ha='center', va='center')

def draw_subblock(x, y, w, h, text, subtext, border_color='#94A3B8', bg='#FFFFFF', fsize=8.5):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                         facecolor=bg, edgecolor=border_color, linewidth=1.2)
    ax.add_patch(box)
    if subtext:
        ax.text(x + w/2, y + h*0.62, text, color=C_TEXT_DARK, fontsize=fsize, fontweight='bold', ha='center', va='center')
        ax.text(x + w/2, y + h*0.26, subtext, color=C_TEXT_MUTED, fontsize=fsize-1.5, ha='center', va='center')
    else:
        ax.text(x + w/2, y + h*0.5, text, color=C_TEXT_DARK, fontsize=fsize, fontweight='bold', ha='center', va='center')

def draw_arrow(x1, y1, x2, y2, color='#475569', lw=1.8, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->,head_length=0.45,head_width=0.3",
                                color=color, lw=lw, shrinkA=2, shrinkB=2))
    if label:
        ax.text((x1 + x2)/2, (y1 + y2)/2 + 2.2, label, color=color, fontsize=7.5, fontweight='bold', ha='center', va='center')

# Title / Header Banner
ax.text(50, 96.5, "1.189B Financial Conformer Foundation Model Architecture",
        color='#0F172A', fontsize=13.5, fontweight='bold', ha='center', va='center')
ax.text(50, 93.0, "Total Parameters: 1,189,135,740 across 283 Verified Tensors • Context: 2,048 Intraday Bars (~34 Hours)",
        color='#475569', fontsize=9.0, ha='center', va='center')

# =========================================================================
# STAGE 1: Input & Feature Engine (x: 2 to 21)
# =========================================================================
draw_container(2, 6, 19, 82, "1. Feature Engine", r"$X_t \in \mathbb{R}^{2048 \times 8}$ (Stride 32m)", C_BORDER_IN)

draw_subblock(3.5, 66, 16, 10, "Raw 1m OHLCV", r"$(O_t, H_t, L_t, C_t, V_t)$", border_color=C_BORDER_IN, bg='#F0FDFA')
draw_arrow(11.5, 66, 11.5, 59, color=C_BORDER_IN)

features = [
    r"1. $r_t = \ln(C_t / C_{t-1})$ [Log Ret]",
    r"2. $g_t = \ln(O_t / C_{t-1})$ [Gap]",
    r"3. $s_t = \ln(H_t / L_t)$ [Spread]",
    r"4. $b_t = \ln(C_t / O_t)$ [Body]",
    r"5. $u_t = \ln(H_t / \max(O_t, C_t))$",
    r"6. $d_t = \ln(\min(O_t, C_t) / L_t)$",
    r"7. $\sigma_{\mathrm{Park}}(20)$ [Parkinson Vol]",
    r"8. $Z_{\mathrm{vol}}(20)$ [Volume Z-Score]"
]

y_pos = 51.5
for feat in features:
    box = FancyBboxPatch((3.5, y_pos), 16, 4.4, boxstyle="round,pad=0.2,rounding_size=0.5",
                         facecolor='#FFFFFF', edgecolor='#CBD5E1', linewidth=0.9)
    ax.add_patch(box)
    ax.text(4.2, y_pos + 2.2, feat, color='#1E293B', fontsize=7.2, va='center')
    y_pos -= 5.1

draw_subblock(3.5, 8.5, 16, 8, "Clipped x_t", r"$[-10.0, +10.0]$ Clamping", border_color=C_BORDER_IN, bg='#CCFBF1', fsize=8.0)
draw_arrow(11.5, y_pos + 4.0, 11.5, 16.5, color=C_BORDER_IN)

# Arrow from Stage 1 to Stage 2
draw_arrow(21, 47, 24, 47, color=C_BORDER_TOK, lw=2.2, label=r"$\mathbb{R}^{2048 \times 8}$")

# =========================================================================
# STAGE 2: Multi-Scale Tokenizer (x: 24 to 45)
# =========================================================================
draw_container(24, 6, 21, 82, "2. Inception Tokenizer", "6 Scales, s=4 (2,046 Ch -> 2,048)", C_BORDER_TOK)

scales = [
    ("Conv1D K=3 (3m)", "C=341, s=4, SiLU"),
    ("Conv1D K=7 (7m)", "C=341, s=4, SiLU"),
    ("Conv1D K=15 (15m)", "C=341, s=4, SiLU"),
    ("Conv1D K=31 (31m)", "C=341, s=4, SiLU"),
    ("Conv1D K=63 (63m)", "C=341, s=4, SiLU"),
    ("Conv1D K=127 (127m)", "C=341, s=4, SiLU"),
]

y_tok = 66
for s_title, s_sub in scales:
    draw_subblock(25.5, y_tok, 18, 6.2, s_title, s_sub, border_color='#93C5FD', bg='#EFF6FF', fsize=7.8)
    y_tok -= 7.2

draw_subblock(25.5, 18.5, 18, 7.5, r"Concat Channels", r"$6 \times 341 = 2,046$ Channels", border_color=C_BORDER_TOK, bg='#DBEAFE')
draw_arrow(34.5, 23.5, 34.5, 26, color=C_BORDER_TOK)

draw_subblock(25.5, 8.5, 18, 7.5, r"Linear + RMSNorm", r"$W_{\mathrm{proj}} \in \mathbb{R}^{2046 \times 2048}$", border_color=C_BORDER_TOK, bg='#BFDBFE')
draw_arrow(34.5, 18.5, 34.5, 16, color=C_BORDER_TOK)

# Arrow from Stage 2 to Stage 3
draw_arrow(45, 47, 48, 47, color=C_BORDER_BCK, lw=2.2, label=r"$\mathbb{R}^{512 \times 2048}$")

# =========================================================================
# STAGE 3: 20 Conformer Blocks Backbone (x: 48 to 74)
# =========================================================================
draw_container(48, 6, 26, 82, "3. Conformer Backbone", r"N=20 Blocks • $d_{\mathrm{model}}=2048$ (1.187B Params)", C_BORDER_BCK)

# Block repetition bracket / callout
ax.text(61, 71.5, "Single Block Detail (l = 1 .. 20)", color=C_BORDER_BCK, fontsize=9.0, fontweight='bold', ha='center')

# GQA Submodule
draw_subblock(49.8, 54, 22.4, 14.5, "Grouped-Query Attention (GQA)", "Pre-RMSNorm • RoPE • H_q=16, H_kv=8\nd_head=128 (Params: 16.78M/blk)", border_color=C_BORDER_BCK, bg='#FAF5FF', fsize=8.2)
ax.text(71.0, 61.2, r"$\oplus$", color=C_BORDER_BCK, fontsize=12, fontweight='bold', va='center')

# Conformer Depthwise Conv
draw_subblock(49.8, 35, 22.4, 15.5, "Conformer Depthwise Conv Module", "Pre-RMSNorm • Linear 2048->4096->GLU\nDepthwise Conv1D K=7, SiLU\nLinear 2048->2048 (Params: 16.78M/blk)", border_color=C_BORDER_BCK, bg='#F5F3FF', fsize=8.2)
ax.text(71.0, 42.7, r"$\oplus$", color=C_BORDER_BCK, fontsize=12, fontweight='bold', va='center')

# SwiGLU FFN
draw_subblock(49.8, 16, 22.4, 15.5, "SwiGLU Feed-Forward Network", r"Pre-RMSNorm • $d_{\mathrm{ff}} = 5504$" + "\n" + r"Gate & Up Linear $\to \mathrm{SiLU} \otimes \to$ Down" + "\n(Params: 33.82M/blk)", border_color=C_BORDER_BCK, bg='#EDE9FE', fsize=8.2)
ax.text(71.0, 23.7, r"$\oplus$", color=C_BORDER_BCK, fontsize=12, fontweight='bold', va='center')

draw_arrow(61, 54, 61, 50.5, color=C_BORDER_BCK)
draw_arrow(61, 35, 61, 31.5, color=C_BORDER_BCK)

# Final Causal Extraction
draw_subblock(49.8, 7.5, 22.4, 6.5, r"Final Causal Token: $h_{512}$", r"$\mathrm{RMSNorm}(H^{(20)}_{512}) \in \mathbb{R}^{2048}$", border_color=C_BORDER_BCK, bg='#DDD6FE', fsize=7.8)
draw_arrow(61, 16, 61, 14, color=C_BORDER_BCK)

# Arrow from Stage 3 to Stage 4
draw_arrow(74, 47, 77, 47, color=C_BORDER_HED, lw=2.2, label=r"$h_{512}$")

# =========================================================================
# STAGE 4: Dual Multi-Horizon Prediction Heads (x: 77 to 98)
# =========================================================================
draw_container(77, 6, 21, 82, "4. Dual Multi-Horizon Heads", "7 Horizons: 1m, 3m, 5m, 15m, 30m, 60m, 1d", C_BORDER_HED)

# Return Head
draw_subblock(78.5, 52, 18, 18, "Expected Return Head", "MLP: 2048 -> 1024 -> 7\nHuber Loss (delta = 0.01)\nForecasts: y_hat_{t,h} in R^7", border_color=C_BORDER_HED, bg='#FEF2F2', fsize=8.2)

# Directional Head
draw_subblock(78.5, 29, 18, 18, "Directional Logit Head", "MLP: 2048 -> 1024 -> 7\nBCE Loss (lambda = 0.5)\nLogits: z_{t,h} in R^7", border_color='#B45309', bg='#FFFBEB', fsize=8.2)

# Target Horizons List
h_box = FancyBboxPatch((78.5, 8.5), 18, 16, boxstyle="round,pad=0.4,rounding_size=0.8",
                       facecolor='#F8FAFC', edgecolor='#CBD5E1', linewidth=1.2)
ax.add_patch(h_box)
ax.text(87.5, 21.5, "Evaluation Targets:", color='#0F172A', fontsize=8.0, fontweight='bold', ha='center')
ax.text(87.5, 17.5, "tau in {1m, 3m, 5m, 15m,", color='#475569', fontsize=7.5, ha='center')
ax.text(87.5, 14.0, "30m, 60m, 390m (1d)}", color='#475569', fontsize=7.5, ha='center')
ax.text(87.5, 10.5, "Joint Multi-Task Objective", color=C_BORDER_HED, fontsize=7.2, fontweight='bold', ha='center')

plt.tight_layout()
out_fig = "papers/figures/fig1_architecture_schematic.png"
plt.savefig(out_fig, dpi=300, bbox_inches='tight', pad_inches=0.08)
plt.close()

print(f"✅ Generated Publication-Grade Architecture Schematic: {out_fig}")
