"""
⚡ ULTRON Systems // Publication-Grade Architecture Schematic (1:1 Print Scale)
Engineered at physical print dimensions (~7.5 in x 4.9 in at 300 DPI)
so font sizes map 1:1 to academic print points with zero micro-scaling down.
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

os.makedirs("papers/figures", exist_ok=True)

# 7.6 x 4.8 inches @ 300 DPI: Maps ~1:1 with ReportLab width=512 pt (7.11 in)
fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=300, facecolor='#ffffff')
ax.set_facecolor('#ffffff')
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# High-contrast academic color palette
C_BG_BOX     = '#F8FAFC'
C_BORDER_IN  = '#0F766E'  # Teal
C_BORDER_TOK = '#1D4ED8'  # Blue
C_BORDER_BCK = '#6D28D9'  # Purple
C_BORDER_HED = '#B91C1C'  # Red
C_TEXT_DARK  = '#0F172A'
C_TEXT_MUTED = '#1E293B'  # High-contrast dark slate

def draw_container(x, y, w, h, title, subtitle, border_color):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                         facecolor=C_BG_BOX, edgecolor=border_color, linewidth=1.6)
    ax.add_patch(box)
    ax.text(x + w/2, y + h - 4.5, title, color=border_color, fontsize=8.8, fontweight='bold', ha='center', va='center')
    ax.text(x + w/2, y + h - 8.8, subtitle, color=C_TEXT_MUTED, fontsize=6.8, fontweight='bold', ha='center', va='center')

def draw_subblock(x, y, w, h, text, subtext, border_color='#94A3B8', bg='#FFFFFF', fsize=7.4):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                         facecolor=bg, edgecolor=border_color, linewidth=1.1)
    ax.add_patch(box)
    if subtext:
        ax.text(x + w/2, y + h*0.65, text, color=C_TEXT_DARK, fontsize=fsize, fontweight='bold', ha='center', va='center')
        ax.text(x + w/2, y + h*0.28, subtext, color=C_TEXT_MUTED, fontsize=fsize-1.0, fontweight='bold', ha='center', va='center')
    else:
        ax.text(x + w/2, y + h*0.5, text, color=C_TEXT_DARK, fontsize=fsize, fontweight='bold', ha='center', va='center')

def draw_arrow(x1, y1, x2, y2, color='#1E293B', lw=1.5, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->,head_length=0.42,head_width=0.28",
                                color=color, lw=lw, shrinkA=2, shrinkB=2))
    if label:
        ax.text((x1 + x2)/2, (y1 + y2)/2 + 2.5, label, color=color, fontsize=6.6, fontweight='bold', ha='center', va='center')

# Header
ax.text(50, 96.5, "1.189B Financial Conformer Foundation Model Architecture",
        color='#0F172A', fontsize=10.5, fontweight='bold', ha='center', va='center')
ax.text(50, 92.5, "283 Verified Tensors • 20 Blocks • Context: 2,048 Intraday 1m Bars (~34 Trading Hours)",
        color='#334155', fontsize=7.2, fontweight='bold', ha='center', va='center')

# =========================================================================
# STAGE 1: Feature Engine (x: 1.5 to 21.5)
# =========================================================================
draw_container(1.5, 3.5, 20, 85, "1. Feature Engine", r"$\mathbf{X}_t \in \mathbb{R}^{2048 \times 8}$ (Stride 32m)", C_BORDER_IN)
draw_subblock(3.0, 68.5, 17, 9.5, "Raw 1m OHLCV Stream", r"$(O_t, H_t, L_t, C_t, V_t)$", border_color=C_BORDER_IN, bg='#F0FDFA', fsize=7.4)
draw_arrow(11.5, 68.5, 11.5, 61.5, color=C_BORDER_IN)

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

y_pos = 54.0
for feat in features:
    box = FancyBboxPatch((3.0, y_pos), 17, 4.3, boxstyle="round,pad=0.2,rounding_size=0.5",
                         facecolor='#FFFFFF', edgecolor='#CBD5E1', linewidth=0.9)
    ax.add_patch(box)
    ax.text(3.7, y_pos + 2.15, feat, color='#0F172A', fontsize=6.5, fontweight='bold', va='center')
    y_pos -= 5.1

draw_subblock(3.0, 6.0, 17, 7.8, "Clipped Feature Vector", r"$\mathbf{x}_t \in [-10.0, +10.0]^8$", border_color=C_BORDER_IN, bg='#CCFBF1', fsize=7.2)
draw_arrow(11.5, y_pos + 4.2, 11.5, 14.2, color=C_BORDER_IN)

# Arrow from Stage 1 to Stage 2
draw_arrow(21.5, 46, 24.5, 46, color=C_BORDER_TOK, lw=1.8, label=r"$\mathbb{R}^{2048 \times 8}$")

# =========================================================================
# STAGE 2: Multi-Scale Tokenizer (x: 24.5 to 45.5)
# =========================================================================
draw_container(24.5, 3.5, 21, 85, "2. Inception Tokenizer", "6 Kernels, Stride s=4 (2046 -> 2048)", C_BORDER_TOK)

scales = [
    ("Conv1D K=3 (3m)", "C=341, s=4, SiLU"),
    ("Conv1D K=7 (7m)", "C=341, s=4, SiLU"),
    ("Conv1D K=15 (15m)", "C=341, s=4, SiLU"),
    ("Conv1D K=31 (31m)", "C=341, s=4, SiLU"),
    ("Conv1D K=63 (63m)", "C=341, s=4, SiLU"),
    ("Conv1D K=127 (127m)", "C=341, s=4, SiLU"),
]

y_tok = 68.5
for s_title, s_sub in scales:
    draw_subblock(26.0, y_tok, 18, 6.2, s_title, s_sub, border_color='#93C5FD', bg='#EFF6FF', fsize=7.1)
    y_tok -= 7.4

draw_subblock(26.0, 18.5, 18, 7.8, "Channel Concatenation", r"$6 \times 341 = 2,046$ Channels", border_color=C_BORDER_TOK, bg='#DBEAFE', fsize=7.2)
draw_arrow(35.0, 23.5, 35.0, 26.3, color=C_BORDER_TOK)

draw_subblock(26.0, 6.0, 18, 8.0, "Linear Proj + RMSNorm", r"$\mathbf{W}_{\mathrm{proj}} \in \mathbb{R}^{2046 \times 2048}$", border_color=C_BORDER_TOK, bg='#BFDBFE', fsize=7.1)
draw_arrow(35.0, 18.5, 35.0, 14.5, color=C_BORDER_TOK)

# Arrow from Stage 2 to Stage 3
draw_arrow(45.5, 46, 48.5, 46, color=C_BORDER_BCK, lw=1.8, label=r"$\mathbf{H}^{(0)} \in \mathbb{R}^{512 \times 2048}$")

# =========================================================================
# STAGE 3: 20 Conformer Blocks Backbone (x: 48.5 to 75.5)
# =========================================================================
draw_container(48.5, 3.5, 27, 85, "3. Conformer Backbone", r"N=20 Blocks • $d=2048$ (1.187B Params)", C_BORDER_BCK)

ax.text(62.0, 73.2, "Block Structure (l = 1 .. 20)", color=C_BORDER_BCK, fontsize=7.8, fontweight='bold', ha='center')

# GQA Submodule
draw_subblock(50.2, 55.5, 23.6, 15.0, "Grouped-Query Attention (GQA)", "Pre-RMSNorm • RoPE Pos Embed\n16 Query / 8 KV Heads • d_head=128\n(16.78M Params / Block)", border_color=C_BORDER_BCK, bg='#FAF5FF', fsize=7.1)
ax.text(72.5, 63.0, r"$\oplus$", color=C_BORDER_BCK, fontsize=11, fontweight='bold', va='center')

# Conformer Depthwise Conv
draw_subblock(50.2, 36.0, 23.6, 16.0, "Conformer Depthwise Conv", "Pre-RMSNorm • Linear 2048->4096->GLU\nDepthwise Conv1D K=7, SiLU\nLinear 2048->2048 (16.78M Params/Blk)", border_color=C_BORDER_BCK, bg='#F5F3FF', fsize=7.1)
ax.text(72.5, 44.0, r"$\oplus$", color=C_BORDER_BCK, fontsize=11, fontweight='bold', va='center')

# SwiGLU FFN
draw_subblock(50.2, 16.5, 23.6, 16.0, "SwiGLU Feed-Forward FFN", r"Pre-RMSNorm • $d_{\mathrm{ff}} = 5,504$" + "\n" + r"Gate & Up Linear $\to \mathrm{SiLU} \otimes \to$ Down" + "\n(33.82M Params / Block)", border_color=C_BORDER_BCK, bg='#EDE9FE', fsize=7.1)
ax.text(72.5, 24.5, r"$\oplus$", color=C_BORDER_BCK, fontsize=11, fontweight='bold', va='center')

draw_arrow(62.0, 55.5, 62.0, 52.0, color=C_BORDER_BCK)
draw_arrow(62.0, 36.0, 62.0, 32.5, color=C_BORDER_BCK)

# Final Causal Extraction
draw_subblock(50.2, 5.5, 23.6, 7.5, r"Final Causal Token: $\mathbf{h}_{512}$", r"$\mathrm{RMSNorm}(\mathbf{H}^{(20)}_{512}) \in \mathbb{R}^{2048}$", border_color=C_BORDER_BCK, bg='#DDD6FE', fsize=7.0)
draw_arrow(62.0, 16.5, 62.0, 13.5, color=C_BORDER_BCK)

# Arrow from Stage 3 to Stage 4
draw_arrow(75.5, 46, 78.5, 46, color=C_BORDER_HED, lw=1.8, label=r"$\mathbf{h}_{512}$")

# =========================================================================
# STAGE 4: Dual Multi-Horizon Prediction Heads (x: 78.5 to 98.5)
# =========================================================================
draw_container(78.5, 3.5, 20, 85, "4. Dual Multi-Horizon Heads", "7 Horizons: 1m, 3m, 5m, 15m, 30m, 60m, 1d", C_BORDER_HED)

# Return Head
draw_subblock(80.0, 53.5, 17, 19, "Expected Return Head", "MLP: 2048 -> 1024 -> 7\nHuber Loss (delta = 0.01)\nForecasts: y_hat_{t,h} in R^7", border_color=C_BORDER_HED, bg='#FEF2F2', fsize=7.2)

# Directional Head
draw_subblock(80.0, 29.5, 17, 19, "Directional Logit Head", "MLP: 2048 -> 1024 -> 7\nBCE Loss (lambda = 0.5)\nLogits: z_{t,h} in R^7", border_color='#B45309', bg='#FFFBEB', fsize=7.2)

# Target Horizons List
h_box = FancyBboxPatch((80.0, 5.5), 17, 19, boxstyle="round,pad=0.35,rounding_size=0.8",
                       facecolor='#F8FAFC', edgecolor='#CBD5E1', linewidth=1.2)
ax.add_patch(h_box)
ax.text(88.5, 20.5, "Evaluation Horizons:", color='#0F172A', fontsize=7.2, fontweight='bold', ha='center')
ax.text(88.5, 16.5, "tau in {1m, 3m, 5m, 15m,", color='#1E293B', fontsize=6.8, fontweight='bold', ha='center')
ax.text(88.5, 12.8, "30m, 60m, 390m (1d)}", color='#1E293B', fontsize=6.8, fontweight='bold', ha='center')
ax.text(88.5, 8.8, "Joint Multi-Task Loss", color=C_BORDER_HED, fontsize=6.8, fontweight='bold', ha='center')

plt.tight_layout()
out_fig = "papers/figures/fig1_architecture_schematic.png"
plt.savefig(out_fig, dpi=300, bbox_inches='tight', pad_inches=0.04)
plt.close()

print(f"✅ Generated 1:1 Print-Scale Architecture Schematic: {out_fig}")
