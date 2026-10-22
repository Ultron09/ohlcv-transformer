"""
⚡ ULTRON Systems // Publication-Grade Math Equation Renderer (300 DPI)
Renders clean, beautiful LaTeX formulas with authentic computer modern math typography.
"""
import os
import matplotlib.pyplot as plt
import matplotlib as mpl

os.makedirs("papers/figures/equations", exist_ok=True)

# Configure matplotlib for publication math rendering
plt.style.use('default')
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['DejaVu Serif', 'Times New Roman', 'serif']
mpl.rcParams['mathtext.fontset'] = 'cm'

EQUATIONS = {
    "eq1_features": (
        r"$\mathbf{x}_t = \mathrm{clip}\left(\left[\ln\frac{C_t}{C_{t-1}},\,\ln\frac{O_t}{C_{t-1}},\,\ln\frac{H_t}{L_t},\,\ln\frac{C_t}{O_t},\,\ln\frac{H_t}{\max(O_t,C_t)},\,\ln\frac{\min(O_t,C_t)}{L_t},\,\sigma_{\mathrm{Park}}(20),\,Z_{\mathrm{vol}}(20)\right],\, -10,\, +10\right)$",
        10.5, 9.2, 0.55
    ),
    "eq2_tokenizer": (
        r"$\mathbf{H}^{(0)} = \mathrm{RMSNorm}\left(\mathrm{Concat}_{k \in \{3,7,15,31,63,127\}}\left[\mathrm{SiLU}\left(\mathrm{Conv1D}_{k,\,s=4}(\mathbf{X}_t)\right)\right]\,\mathbf{W}_{\mathrm{proj}}\right) \in \mathbb{R}^{512 \times 2048}$",
        11.0, 8.8, 0.52
    ),
    "eq3_conformer": (
        r"$\mathbf{H}^{(l)} = \mathbf{H}_{\mathrm{conv}}^{(l)} + \left(\mathrm{SiLU}\left(\mathrm{RMSNorm}(\mathbf{H}_{\mathrm{conv}}^{(l)})\,\mathbf{W}_{\mathrm{gate}}\right) \odot \left(\mathrm{RMSNorm}(\mathbf{H}_{\mathrm{conv}}^{(l)})\,\mathbf{W}_{\mathrm{up}}\right)\right)\,\mathbf{W}_{\mathrm{down}}, \quad l=1\dots 20$",
        11.0, 9.0, 0.52
    ),
    "eq4_loss": (
        r"$\mathcal{L}_{\mathrm{Total}} = \frac{1}{7}\sum_{h=1}^7 \mathrm{Huber}_{0.01}(\hat{y}_{t,h},\,y_{t,h}) \;+\; \frac{1}{2}\cdot\frac{1}{7}\sum_{h=1}^7 \mathrm{BCEWithLogits}(z_{t,h},\,\mathbb{I}(y_{t,h} > 0))$",
        11.0, 8.5, 0.55
    ),
    "eq5_cal_auc": (
        r"$z^{\mathrm{cal}}_{t,h} = z_{t,h} - \frac{1}{W}\sum_{j=1}^W z_{t-j,h};\quad \mathrm{Acc}_{\mathrm{cal}}(h) = \mathbb{P}\left(\mathbb{I}(z^{\mathrm{cal}}_{t,h} > 0) = \mathbb{I}(y_{t,h} > 0)\right),\quad \mathrm{NZAUC}(h) = \mathrm{AUC}\left(z_{t,h},\,y_{t,h} \mid y_{t,h} \neq 0\right)$",
        10.5, 9.2, 0.52
    ),
    "eq6_law_cosines": (
        r"$\cos_{\mathrm{exact}}(\mathbf{W}_m^{(A)},\,\mathbf{W}_m^{(B)}) = \frac{\|\mathbf{W}_m^{(A)}\|_F^2 + \|\mathbf{W}_m^{(B)}\|_F^2 - \|\Delta\mathbf{W}_m\|_F^2}{2\,\|\mathbf{W}_m^{(A)}\|_F\,\|\mathbf{W}_m^{(B)}\|_F} = \frac{1 + r_m^2 - \delta_F^2}{2\,r_m} \;\geq\; \sqrt{1 - \delta_F^2}$",
        11.0, 8.8, 0.58
    ),
    "eq7_rms_decomp": (
        r"$\|\Delta\mathbf{W}_m\|_{\mathrm{RMS}} = \sqrt{\frac{\|\Delta\mathbf{W}_m\|_F^2}{P_m}},\quad \|\mathbf{W}_m^{(A)}\|_{\mathrm{RMS}} = \sqrt{\frac{\|\mathbf{W}_m^{(A)}\|_F^2}{P_m}} \quad\Longrightarrow\quad \delta_F(M_m) = \frac{\|\Delta\mathbf{W}_m\|_{\mathrm{RMS}}}{\|\mathbf{W}_m^{(A)}\|_{\mathrm{RMS}}}$",
        11.0, 8.8, 0.58
    ),
    "eq8_ablation_l2": (
        r"$\mathcal{L}_{2,\mathrm{raw}}(h) = \frac{\|\Delta\mathbf{z}_h\|_2}{\|\mathbf{z}_h^{(0)}\|_2},\quad \mathcal{L}_{2,\mathrm{cent}}(h) = \frac{\|\Delta\mathbf{z}_h - \overline{\Delta\mathbf{z}_h}\|_2}{\|\mathbf{z}_h^{(0)} - \overline{\mathbf{z}_h^{(0)}}\|_2},\quad \mathrm{RMS}(\Delta\mathbf{z}_h) = \frac{\|\Delta\mathbf{z}_h\|_2}{\sqrt{N}}$",
        11.0, 8.8, 0.58
    ),
    "eq9_backtest_sr": (
        r"$R_{p,t}^{\mathrm{net}}(c) = R_{p,t}^{\mathrm{gross}} - c\cdot\mathrm{Turnover}_t,\quad \mathrm{SR} = \sqrt{258}\,\frac{\mathrm{mean}(R_{\mathrm{step}})}{\mathrm{std}(R_{\mathrm{step}})},\quad \mathrm{BE}_{\mathrm{state}} = \frac{\mathrm{mean}(R^{\mathrm{gross}})}{\mathrm{mean}(\mathrm{Turnover})}$",
        11.0, 8.8, 0.55
    )
}

for name, (eq_tex, fsize, fwidth, fheight) in EQUATIONS.items():
    fig = plt.figure(figsize=(fwidth, fheight), dpi=300)
    fig.patch.set_facecolor('#F8FAFC')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    ax.set_facecolor('#F8FAFC')
    ax.text(0.5, 0.5, eq_tex, fontsize=fsize, va='center', ha='center', color='#0F172A')
    
    out_path = f"papers/figures/equations/{name}.png"
    plt.savefig(out_path, dpi=300, facecolor='#F8FAFC', bbox_inches='tight', pad_inches=0.03)
    plt.close()
    print(f"✅ Rendered Equation: {out_path}")

print("🏆 All 9 Publication-Grade LaTeX Equations Rendered at 300 DPI!")
