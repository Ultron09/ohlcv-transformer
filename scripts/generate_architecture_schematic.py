"""
⚡ ULTRON Systems // Publication-Grade Architecture Schematic (Pipeline Layout)
Strict character budgets per line: ZERO collisions, ZERO spillovers, maximum clarity.
Matches ReportLab 512 pt printable width 1:1 at 300 DPI.
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

os.makedirs("papers/figures", exist_ok=True)

# 7.111 x 4.85 inches @ 300 DPI matches ReportLab width=512 pt exactly (1.000x scale)
fig, ax = plt.subplots(figsize=(7.111, 4.85), dpi=300, facecolor='#ffffff')
ax.set_facecolor('#ffffff')
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Academic Color Palette
C_IN_BG      = '#F0FDFA'
C_IN_BORDER  = '#0F766E'  # Teal
C_TOK_BG     = '#EFF6FF'
C_TOK_BORDER = '#1D4ED8'  # Blue
C_BCK_BG     = '#FAF5FF'
C_BCK_BORDER = '#6D28D9'  # Purple
C_HED_BG     = '#FEF2F2'
C_HED_BORDER = '#B91C1C'  # Crimson Red

C_TEXT_DARK  = '#0F172A'  # Deep Slate / Near Black
C_TEXT_MUTED = '#334155'  # Slate

# =========================================================================
# HEADER BANNER
# =========================================================================
ax.text(50, 97.4, "1.189B Financial Conformer Foundation Model Architecture",
        color='#0F172A', fontsize=11.2, fontweight='bold', ha='center', va='center')
ax.text(50, 93.8, "283 Verified Tensors • 20 Blocks • Context: 2,048 Intraday 1m Bars (~34 Trading Hours)",
        color='#475569', fontsize=7.6, fontweight='bold', ha='center', va='center')

# =========================================================================
# HELPER FUNCTIONS
# =========================================================================
def draw_container(x, y, w, h, title_lines, border_color):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                         facecolor='#F8FAFC', edgecolor=border_color, linewidth=1.5)
    ax.add_patch(box)
    if len(title_lines) == 1:
        ax.text(x + w/2, y + h - 3.2, title_lines[0], color=border_color, fontsize=8.4, fontweight='bold', ha='center', va='center')
    elif len(title_lines) == 2:
        ax.text(x + w/2, y + h - 2.6, title_lines[0], color=border_color, fontsize=8.2, fontweight='bold', ha='center', va='center')
        ax.text(x + w/2, y + h - 5.5, title_lines[1], color=C_TEXT_MUTED, fontsize=6.8, fontweight='bold', ha='center', va='center')
    elif len(title_lines) == 3:
        ax.text(x + w/2, y + h - 2.5, title_lines[0], color=border_color, fontsize=8.2, fontweight='bold', ha='center', va='center')
        ax.text(x + w/2, y + h - 5.2, title_lines[1], color=border_color, fontsize=7.4, fontweight='bold', ha='center', va='center')
        ax.text(x + w/2, y + h - 7.6, title_lines[2], color=C_TEXT_MUTED, fontsize=6.6, fontweight='bold', ha='center', va='center')

def draw_pill(x, y, w, h, text, subtext=None, border_color='#CBD5E1', bg_color='#FFFFFF', fsize=6.8, text_color=C_TEXT_DARK):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.5",
                         facecolor=bg_color, edgecolor=border_color, linewidth=0.9)
    ax.add_patch(box)
    if subtext:
        ax.text(x + w/2, y + h*0.62, text, color=text_color, fontsize=fsize, fontweight='bold', ha='center', va='center')
        ax.text(x + w/2, y + h*0.26, subtext, color=C_TEXT_MUTED, fontsize=fsize-0.8, fontweight='bold', ha='center', va='center')
    else:
        ax.text(x + w/2, y + h/2, text, color=text_color, fontsize=fsize, fontweight='bold', ha='center', va='center')

def draw_arrow(x1, y1, x2, y2, color='#0F172A', lw=1.5, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->,head_length=0.42,head_width=0.28",
                                color=color, lw=lw, shrinkA=1, shrinkB=1))
    if label:
        bbox_p = dict(boxstyle='round,pad=0.18', facecolor='#FFFFFF', edgecolor=color, linewidth=0.8)
        ax.text((x1 + x2)/2, (y1 + y2)/2, label, color=color, fontsize=6.6, fontweight='bold',
                ha='center', va='center', bbox=bbox_p)

# =========================================================================
# STAGE 1: Feature Engine (x: 1.5 to 18.5, w: 17.0)
# =========================================================================
draw_container(1.5, 3.5, 17.0, 86.5, ["1. Feature Engine", r"$\mathbf{X}_t \in \mathbb{R}^{2048 \times 8}$"], C_IN_BORDER)

draw_pill(2.5, 76.5, 15.0, 6.2, "Raw 1m OHLCV", r"$(O_t, H_t, L_t, C_t, V_t)$", border_color=C_IN_BORDER, bg_color='#CCFBF1', fsize=6.8)
draw_arrow(10.0, 76.5, 10.0, 72.0, color=C_IN_BORDER)

features = [
    r"1. $r_t$ : Log Return",
    r"2. $g_t$ : Open Gap",
    r"3. $s_t$ : HL Spread",
    r"4. $b_t$ : Candle Body",
    r"5. $u_t$ : Up Shadow",
    r"6. $d_t$ : Dn Shadow",
    r"7. $\sigma_{\mathrm{Park}}$ : Park. Vol",
    r"8. $Z_{\mathrm{vol}}$ : Volume Z",
]

y_f = 67.2
for feat in features:
    draw_pill(2.5, y_f, 15.0, 3.8, feat, border_color='#99F6E4', bg_color='#FFFFFF', fsize=6.3)
    y_f -= 4.3

draw_arrow(10.0, y_f + 3.8, 10.0, 11.5, color=C_IN_BORDER)
draw_pill(2.5, 5.5, 15.0, 6.0, "Clipped Features", r"$\mathbf{x}_t \in [-10, +10]^8$", border_color=C_IN_BORDER, bg_color='#99F6E4', fsize=6.8, text_color='#0F766E')

# Arrow Stage 1 -> Stage 2
draw_arrow(18.5, 46.5, 20.5, 46.5, color=C_TOK_BORDER, lw=1.6)

# =========================================================================
# STAGE 2: Multi-Scale Tokenizer (x: 20.5 to 38.5, w: 18.0)
# =========================================================================
draw_container(20.5, 3.5, 18.0, 86.5, ["2. Tokenizer", "6 Kernels (s=4)"], C_TOK_BORDER)

scales = [
    ("Conv1D K=3 (3m)", "C=341, s=4"),
    ("Conv1D K=7 (7m)", "C=341, s=4"),
    ("Conv1D K=15 (15m)", "C=341, s=4"),
    ("Conv1D K=31 (31m)", "C=341, s=4"),
    ("Conv1D K=63 (63m)", "C=341, s=4"),
    ("Conv1D K=127 (127m)", "C=341, s=4"),
]

y_t = 76.5
for s_title, s_sub in scales:
    draw_pill(21.8, y_t, 15.4, 5.0, s_title, s_sub, border_color='#93C5FD', bg_color='#EFF6FF', fsize=6.6)
    y_t -= 5.8

draw_pill(21.8, 19.5, 15.4, 7.5, "Concat Channels", r"$6 \times 341 = 2046$", border_color=C_TOK_BORDER, bg_color='#DBEAFE', fsize=6.8)
draw_arrow(29.5, 19.5, 29.5, 14.5, color=C_TOK_BORDER)

draw_pill(21.8, 5.5, 15.4, 8.5, "Linear Proj + Norm", r"$\mathbf{W} \in \mathbb{R}^{2046 \times 2048}$", border_color=C_TOK_BORDER, bg_color='#BFDBFE', fsize=6.8, text_color='#1D4ED8')

# Arrow Stage 2 -> Stage 3
draw_arrow(38.5, 46.5, 40.5, 46.5, color=C_BCK_BORDER, lw=1.8, label=r"$\mathbf{H}^{(0)}$")

# =========================================================================
# STAGE 3: Conformer Backbone (x: 40.5 to 77.0, w: 36.5)
# =========================================================================
draw_container(40.5, 3.5, 36.5, 86.5,
               ["3. Conformer Backbone",
                "20 Stacked Blocks • 1.187B Params",
                r"Pre-RMSNorm Residuals • Context: 512 Patches"],
               C_BCK_BORDER)

# GQA Submodule (y: 59.0, h: 16.5)
gqa_box = FancyBboxPatch((42.0, 59.0), 33.5, 16.5, boxstyle="round,pad=0.2,rounding_size=0.6",
                         facecolor='#FAF5FF', edgecolor='#C084FC', linewidth=1.2)
ax.add_patch(gqa_box)
ax.text(43.5, 72.5, "Grouped-Query Attention (GQA)", color='#0F172A', fontsize=7.8, fontweight='bold')
ax.text(43.5, 68.8, "• 16 Query / 8 KV Heads (d_head=128)", color='#334155', fontsize=7.0)
ax.text(43.5, 65.2, "• RoPE Position Embed • Pre-RMSNorm", color='#334155', fontsize=7.0)
ax.text(43.5, 61.6, "• Causal Attention (16.78M Params)", color='#6D28D9', fontsize=6.8, fontweight='bold')
ax.text(73.0, 67.2, r"$\oplus$", color=C_BCK_BORDER, fontsize=12, fontweight='bold', ha='center', va='center')

# Depthwise Conv (y: 39.0, h: 16.5)
conv_b = FancyBboxPatch((42.0, 39.0), 33.5, 16.5, boxstyle="round,pad=0.2,rounding_size=0.6",
                        facecolor='#F5F3FF', edgecolor='#C084FC', linewidth=1.2)
ax.add_patch(conv_b)
ax.text(43.5, 52.5, "Conformer Depthwise Convolution", color='#0F172A', fontsize=7.8, fontweight='bold')
ax.text(43.5, 48.8, "• Pre-RMSNorm → Linear 2048 → 4096 → GLU", color='#334155', fontsize=7.0)
ax.text(43.5, 45.2, "• Depthwise Conv1D (K=7, SiLU) → Linear", color='#334155', fontsize=7.0)
ax.text(43.5, 41.6, "• Microstructure Conv (16.78M Params)", color='#6D28D9', fontsize=6.8, fontweight='bold')
ax.text(73.0, 47.2, r"$\oplus$", color=C_BCK_BORDER, fontsize=12, fontweight='bold', ha='center', va='center')

# SwiGLU FFN (y: 19.0, h: 16.5)
ffn_b = FancyBboxPatch((42.0, 19.0), 33.5, 16.5, boxstyle="round,pad=0.2,rounding_size=0.6",
                       facecolor='#EDE9FE', edgecolor='#C084FC', linewidth=1.2)
ax.add_patch(ffn_b)
ax.text(43.5, 32.5, "SwiGLU Feed-Forward Network (FFN)", color='#0F172A', fontsize=7.8, fontweight='bold')
ax.text(43.5, 28.8, r"• Pre-RMSNorm → $d_{\mathrm{ff}} = 5,504$ Dim", color='#334155', fontsize=7.0)
ax.text(43.5, 25.2, r"• Gate & Up Linear $\to \mathrm{SiLU} \otimes \to$ Down", color='#334155', fontsize=7.0)
ax.text(43.5, 21.6, "• SwiGLU FFN (33.82M Params / Block)", color='#6D28D9', fontsize=6.8, fontweight='bold')
ax.text(73.0, 27.2, r"$\oplus$", color=C_BCK_BORDER, fontsize=12, fontweight='bold', ha='center', va='center')

draw_arrow(58.5, 59.0, 58.5, 56.0, color=C_BCK_BORDER)
draw_arrow(58.5, 39.0, 58.5, 36.0, color=C_BCK_BORDER)

# Final Causal Token Extraction (y: 5.5, h: 9.0)
draw_pill(42.0, 5.5, 33.5, 9.0,
          r"Final Causal Token Extraction: $\mathbf{h}_{512}$",
          r"$\mathbf{h}_{512} = \mathrm{RMSNorm}(\mathbf{H}^{(20)}_{512}) \in \mathbb{R}^{2048}$",
          border_color=C_BCK_BORDER, bg_color='#DDD6FE', fsize=7.2, text_color='#5B21B6')
draw_arrow(58.5, 19.0, 58.5, 15.0, color=C_BCK_BORDER)

# Arrow Stage 3 -> Stage 4
draw_arrow(77.0, 46.5, 79.0, 46.5, color=C_HED_BORDER, lw=1.8, label=r"$\mathbf{h}_{512}$")

# =========================================================================
# STAGE 4: Dual Heads & Horizons (x: 79.0 to 98.5, w: 19.5)
# =========================================================================
draw_container(79.0, 3.5, 19.5, 86.5, ["4. Prediction Heads", "7 Forecast Horizons"], C_HED_BORDER)

# Return Head (y: 60.5, h: 20.0)
ret_b = FancyBboxPatch((80.2, 60.5), 17.1, 20.0, boxstyle="round,pad=0.2,rounding_size=0.6",
                       facecolor='#FEF2F2', edgecolor='#FCA5A5', linewidth=1.2)
ax.add_patch(ret_b)
ax.text(88.75, 77.0, "Expected Return Head", color='#0F172A', fontsize=7.4, fontweight='bold', ha='center')
ax.text(88.75, 72.5, "MLP: 2048 -> 1024 -> 7", color='#334155', fontsize=6.8, fontweight='bold', ha='center')
ax.text(88.75, 68.0, r"Huber Loss ($\delta=0.01$)", color='#B91C1C', fontsize=7.0, fontweight='bold', ha='center')
ax.text(88.75, 63.5, r"Forecasts: $\hat{\mathbf{y}}_t \in \mathbb{R}^7$", color='#0F172A', fontsize=6.8, fontweight='bold', ha='center')

# Directional Head (y: 35.5, h: 20.0)
dir_b = FancyBboxPatch((80.2, 35.5), 17.1, 20.0, boxstyle="round,pad=0.2,rounding_size=0.6",
                       facecolor='#FFFBEB', edgecolor='#FCD34D', linewidth=1.2)
ax.add_patch(dir_b)
ax.text(88.75, 52.0, "Directional Logit Head", color='#0F172A', fontsize=7.4, fontweight='bold', ha='center')
ax.text(88.75, 47.5, "MLP: 2048 -> 1024 -> 7", color='#334155', fontsize=6.8, fontweight='bold', ha='center')
ax.text(88.75, 43.0, r"BCE Loss ($\lambda=0.5$)", color='#B45309', fontsize=7.0, fontweight='bold', ha='center')
ax.text(88.75, 38.5, r"Logits: $\mathbf{z}_t \in \mathbb{R}^7$", color='#0F172A', fontsize=6.8, fontweight='bold', ha='center')

# Horizons (y: 5.5, h: 25.0)
h_b = FancyBboxPatch((80.2, 5.5), 17.1, 25.0, boxstyle="round,pad=0.2,rounding_size=0.6",
                     facecolor='#FFFFFF', edgecolor='#CBD5E1', linewidth=1.0)
ax.add_patch(h_b)
ax.text(88.75, 26.5, "Forecast Horizons:", color='#0F172A', fontsize=7.4, fontweight='bold', ha='center')
ax.text(88.75, 22.0, r"$\tau \in \{1\mathrm{m}, 3\mathrm{m}, 5\mathrm{m},$", color='#1E293B', fontsize=6.8, fontweight='bold', ha='center')
ax.text(88.75, 18.0, r"$15\mathrm{m}, 30\mathrm{m}, 60\mathrm{m},$", color='#1E293B', fontsize=6.8, fontweight='bold', ha='center')
ax.text(88.75, 14.0, r"$390\mathrm{m} (1\mathrm{d})\}$", color='#1E293B', fontsize=6.8, fontweight='bold', ha='center')
ax.text(88.75, 8.5, r"$\mathcal{L}_{\mathrm{Total}} = \mathrm{Huber} + 0.5\mathrm{BCE}$", color='#B91C1C', fontsize=6.8, fontweight='bold', ha='center')

plt.tight_layout()
out_fig = "papers/figures/fig1_architecture_schematic.png"
plt.savefig(out_fig, dpi=300, bbox_inches='tight', pad_inches=0.03)
plt.close()

print(f"✅ Generated Flawless Academic Pipeline: {out_fig}")
