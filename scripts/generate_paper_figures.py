"""
⚡ ULTRON Systems // 100% Deterministic Empirical Figure Generator (300 DPI)
Large, bold, high-visibility publication styling.
All legends, axis labels, markers, and tick labels calibrated for effortless print reading.
Rotated x-ticks and generous subplot spacing eliminate text touching/crowding.
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

os.makedirs("papers/figures", exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 10.5
mpl.rcParams['axes.labelsize'] = 10.5
mpl.rcParams['axes.titlesize'] = 11.0
mpl.rcParams['axes.labelweight'] = 'bold'
mpl.rcParams['axes.titleweight'] = 'bold'
mpl.rcParams['xtick.labelsize'] = 8.8
mpl.rcParams['ytick.labelsize'] = 8.8
mpl.rcParams['legend.fontsize'] = 8.8
mpl.rcParams['figure.titlesize'] = 12.5

with open("logs/pretraining_telemetry_verified.json") as f:
    pre_data = json.load(f)

audit_file = "logs/round2_reviewer_audit.json" if os.path.exists("logs/round2_reviewer_audit.json") else "logs/defensible_tier1_audit.json"
with open(audit_file) as f:
    audit = json.load(f)

horizons = ["1m", "3m", "5m", "15m", "30m", "60m", "1d"]

# =========================================================================
# Figure 1: REAL Empirical Pre-Training Telemetry (855 Logged Steps)
# =========================================================================
print("Rendering Figure 1 with High-Visibility Typography...")
records = pre_data["records"]
steps = np.array([r["step"] for r in records])
t_loss = np.array([r["total_loss"] for r in records])
d_acc = np.array([r["dir_acc_total"] for r in records])

def causal_sma(arr, w=25):
    out = np.zeros_like(arr, dtype=np.float64)
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        out[i] = np.mean(arr[lo:i+1])
    return out

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

ax1.scatter(steps, t_loss, color='#94A3B8', s=8, alpha=0.50, label='Raw Telemetry (n=855)')
ax1.plot(steps, causal_sma(t_loss, 25), color='#0F766E', lw=2.4, label='25-Log Rolling Mean')
ax1.axvline(5010, color='#64748B', linestyle=':', lw=1.4, label='Epoch 1/2 (Step 5,010)')
ax1.axvline(10020, color='#475569', linestyle='--', lw=1.4, label='Epoch 2/3 (Step 10,020)')
ax1.axhline(0.3459, color='#E11D48', linestyle='-.', lw=1.5, label='Base-Rate Floor (0.3459)')
ax1.set_xlabel('Pre-Training Step (Steps 320 – 15,030)')
ax1.set_ylabel('Total Joint Loss (Huber + 0.5 BCE)')
ax1.set_title('(a) Empirical Loss & Variance Contraction')
ax1.set_ylim(0.315, 0.370)
ax1.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.4)
ax1.grid(True, alpha=0.35)

ax2.scatter(steps, d_acc, color='#93C5FD', s=8, alpha=0.50, label='Raw Accuracy (n=855)')
ax2.plot(steps, causal_sma(d_acc, 25), color='#1D4ED8', lw=2.4, label='Rolling Mean (53.2% Mean)')
ax2.axvline(5010, color='#64748B', linestyle=':', lw=1.4)
ax2.axvline(10020, color='#475569', linestyle='--', lw=1.4)
ax2.axhline(50.0, color='#E11D48', linestyle='-.', lw=1.5, label='Martingale Null (50.0%)')
ax2.set_xlabel('Pre-Training Step (Steps 320 – 15,030)')
ax2.set_ylabel('Directional Accuracy (%)')
ax2.set_title('(b) Multi-Horizon Directional Accuracy')
ax2.set_ylim(35.0, 78.0)
ax2.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.4)
ax2.grid(True, alpha=0.35)

plt.subplots_adjust(wspace=0.24)
plt.tight_layout()
fig.savefig("papers/figures/fig1_pretraining_curves.png", dpi=300, bbox_inches='tight', pad_inches=0.08)
plt.close()

# =========================================================================
# Figure 2: 1m Base-Rate / Flat-Bar Decomposition, Return Buckets & Baselines
# =========================================================================
print("Rendering Figure 2 with High-Visibility Typography...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

ep3_24 = audit["multi_checkpoint_oos_and_stress_audit"]["epoch3"]["2024"]["per_horizon"]
ep3_26 = audit["multi_checkpoint_oos_and_stress_audit"]["epoch3"]["2026"]["per_horizon"]
auc_all_24 = [ep3_24[h]["roc_auc"] for h in horizons]
auc_nz_24 = [ep3_24[h]["nonzero_roc_auc"] for h in horizons]
auc_nz_26 = [ep3_26[h]["nonzero_roc_auc"] for h in horizons]

x = np.arange(len(horizons))
w = 0.26
ax1.bar(x - w, auc_all_24, w, label='2024 All-Bar ROC-AUC', color='#0284C7', edgecolor='#0F172A', lw=0.7)
ax1.bar(x, auc_nz_24, w, label='2024 Non-Zero (y≠0) ROC-AUC', color='#0D9488', edgecolor='#0F172A', lw=0.7)
ax1.bar(x + w, auc_nz_26, w, label='2026 Non-Zero (y≠0) ROC-AUC', color='#D97706', edgecolor='#0F172A', lw=0.7)
ax1.axhline(0.5000, color='#E11D48', linestyle='--', lw=1.5, label='Random Null (0.5000)')
ax1.set_xticks(x)
ax1.set_xticklabels(horizons, fontweight='bold')
ax1.set_ylim(0.485, 0.545)
ax1.set_ylabel('ROC-AUC Score')
ax1.set_title('(a) All-Bar vs. Strict Non-Zero ROC-AUC')
ax1.legend(loc='lower left', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.4)
ax1.grid(axis='y', alpha=0.35)

# Panel (b): 1-Minute Return Magnitude Quartiles
buckets = ["Flat (y=0)", "Q1 Micro\n(0.74bp)", "Q2 Small\n(2.02bp)", "Q3 Medium\n(4.03bp)", "Q4 Large\n(11.27bp)"]
cal_acc_24 = [53.96, 53.53, 51.43, 52.51, 50.03]
cal_acc_26 = [53.54, 50.55, 51.00, 51.43, 51.37]
auc_nz_buckets = [0.5000, 0.5375, 0.5273, 0.5349, 0.4999]

xb = np.arange(len(buckets))
wb = 0.26
ax2.bar(xb - wb, cal_acc_24, wb, label='2024 Cal. Accuracy (%)', color='#4F46E5', edgecolor='#0F172A', lw=0.7)
ax2.bar(xb, cal_acc_26, wb, label='2026 Cal. Accuracy (%)', color='#0EA5E9', edgecolor='#0F172A', lw=0.7)
ax2.axhline(50.0, color='#E11D48', linestyle='--', lw=1.5, label='Chance Null (50.0%)')

ax2_twin = ax2.twinx()
ax2_twin.plot(xb, auc_nz_buckets, color='#E11D48', marker='o', lw=2.4, markersize=7.0, label='2024 Non-Zero AUC (Right)')
ax2_twin.axhline(0.5000, color='#E11D48', linestyle=':', lw=1.2)
ax2_twin.set_ylabel('Quartile Non-Zero ROC-AUC', color='#E11D48', fontweight='bold')
ax2_twin.tick_params(axis='y', labelcolor='#E11D48')
ax2_twin.set_ylim(0.485, 0.550)

ax2.set_xticks(xb)
ax2.set_xticklabels(buckets, fontsize=8.2, fontweight='bold')
ax2.set_ylim(47.0, 56.0)
ax2.set_ylabel('Prior-Calibrated Accuracy (%)')
ax2.set_title('(b) 1m Return Magnitude Quartiles (|y|)')
lines_1, labels_1 = ax2.get_legend_handles_labels()
lines_2, labels_2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.0)
ax2.grid(axis='y', alpha=0.35)

plt.subplots_adjust(wspace=0.28)
plt.tight_layout()
fig.savefig("papers/figures/fig2_oos_directional_accuracy.png", dpi=300, bbox_inches='tight', pad_inches=0.08)
plt.close()

# =========================================================================
# Figure 3: Frobenius Drift vs RMS Update Arithmetic & Pre-2024 Stress Forgetting
# =========================================================================
print("Rendering Figure 3 with Rotated X-Ticks & High-Visibility Legends...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=300)

modules = ["Return Head", "Depthwise Conv", "SwiGLU FFN", "Conformer Backbone", "Dir. Head", "GQA Attn", "Inception Tokenizer"]
mod_keys = ["return_regression_head", "sub_depthwise_conv", "sub_swiglu_ffn", "conformer_backbone_all", "directional_class_head", "sub_gqa_attention", "inception_tokenizer"]

wd = audit["weight_drift_and_cosine_audit"]
drift_wf24 = [wd["epoch3_to_wf2024"]["by_module"][k]["rel_frobenius_pct"] for k in mod_keys]
drift_wf25 = [wd["epoch3_to_wf2025"]["by_module"][k]["rel_frobenius_pct"] for k in mod_keys]
rms_dw_wf24 = [wd["epoch3_to_wf2024"]["by_module"][k]["rms_update_magnitude"] * 1e4 for k in mod_keys]
rms_w_base = [wd["epoch3_to_wf2024"]["by_module"][k]["rms_weight_norm"] * 50.0 for k in mod_keys]

xm = np.arange(len(modules))
wm = 0.25
ax1.bar(xm - wm, drift_wf24, wm, label='Rel. Drift Ep3→WF24 (%)', color='#0284C7', edgecolor='#0F172A', lw=0.7)
ax1.bar(xm, drift_wf25, wm, label='Rel. Drift Ep3→WF25 (%)', color='#0D9488', edgecolor='#0F172A', lw=0.7)
ax1.bar(xm + wm, rms_dw_wf24, wm, label='Abs. RMS Update ||ΔW||_RMS (×10⁴)', color='#F59E0B', edgecolor='#0F172A', lw=0.7)
ax1.plot(xm, rms_w_base, marker='D', color='#E11D48', lw=2.2, markersize=6.5, linestyle='--', label='Base Weight Norm ||W||_RMS (×50)')
ax1.set_xticks(xm)
ax1.set_xticklabels(modules, fontsize=8.0, fontweight='bold', rotation=22, ha='right')
ax1.set_ylabel('Drift (%) / Scaled RMS Magnitude')
ax1.set_title('(a) Plasticity: Relative Drift vs. Absolute RMS Update')
ax1.legend(loc='upper left', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.2)
ax1.grid(True, alpha=0.35)

# Panel (b): Pre-2024 Historical Stress Regimes & Forward OOS ROC-AUC
cohorts_lbl = ["2020-03 COVID", "2022-06 Rates", "2023-12 Anchor", "Pre-2024 Combined", "2024 OOS", "2025 OOS", "2026 Forward"]
c_keys = ["stress_2020_03", "stress_2022_06", "stress_2023_12", "pre2024_stress", "2024", "2025", "2026"]

mc = audit["multi_checkpoint_oos_and_stress_audit"]
auc_ep3 = [mc["epoch3"][ck]["overall_roc_auc"] for ck in c_keys]
auc_wf24 = [mc["wf2024"][ck]["overall_roc_auc"] for ck in c_keys]
auc_wf25 = [mc["wf2025"][ck]["overall_roc_auc"] for ck in c_keys]

xc = np.arange(len(cohorts_lbl))
wc = 0.25
ax2.bar(xc - wc, auc_ep3, wc, label='Frozen Epoch 3 (2010–2023)', color='#1E3A8A', edgecolor='#0F172A', lw=0.7)
ax2.bar(xc, auc_wf24, wc, label='Online WF-2024 (+2024)', color='#0EA5E9', edgecolor='#0F172A', lw=0.7)
ax2.bar(xc + wc, auc_wf25, wc, label='Online WF-2025 (+2024–25)', color='#10B981', edgecolor='#0F172A', lw=0.7)
ax2.axhline(0.5000, color='#E11D48', linestyle='--', lw=1.5, label='Random Null (0.5000)')
ax2.set_xticks(xc)
ax2.set_xticklabels(cohorts_lbl, fontsize=8.0, fontweight='bold', rotation=22, ha='right')
ax2.set_ylim(0.500, 0.522)
ax2.set_ylabel('7-Horizon Mean ROC-AUC')
ax2.set_title('(b) Stress Forgetting & Forward Transfer')
ax2.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.2)
ax2.grid(axis='y', alpha=0.35)

plt.subplots_adjust(wspace=0.28)
plt.tight_layout()
fig.savefig("papers/figures/fig3_walk_forward_comparison.png", dpi=300, bbox_inches='tight', pad_inches=0.08)
plt.close()

# =========================================================================
# Figure 4: Controlled Mechanistic Kernel Ablation
# =========================================================================
print("Rendering Figure 4 with Rotated X-Ticks & High-Visibility Legends...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=300)

ab = audit["mechanistic_kernel_ablation_controlled"]
ab_keys = ["MeanAblate_K3", "MeanAblate_K7", "MeanAblate_K15", "MeanAblate_K31", "MeanAblate_K63", "MeanAblate_K127", "Random_341ch_Control", "MeanAblate_Micro_K3_K7", "MeanAblate_Meso_K15_K31", "MeanAblate_Macro_K63_K127", "Random_682ch_Control"]
ab_lbls = ["K=3", "K=7", "K=15", "K=31", "K=63", "K=127", "Rand 341ch", "Micro(3,7)", "Meso(15,31)", "Macro(63,127)", "Rand 682ch"]

cent_mean = [ab["mean_ablations"][k]["mean_centered_logit_l2_pct"] for k in ab_keys]
cent_zero = [ab["zero_ablations"][k.replace("MeanAblate_", "ZeroAblate_")]["mean_centered_logit_l2_pct"] for k in ab_keys]

xa = np.arange(len(ab_lbls))
wa = 0.36
ax1.bar(xa - wa/2, cent_mean, wa, label='Mean-Ablation (Centered L2 %)', color='#4F46E5', edgecolor='#0F172A', lw=0.7)
ax1.bar(xa + wa/2, cent_zero, wa, label='Zero-Ablation (Centered L2 %)', color='#0EA5E9', edgecolor='#0F172A', lw=0.7)
ax1.axhline(ab["mean_ablations"]["Random_341ch_Control"]["mean_centered_logit_l2_pct"], color='#E11D48', linestyle=':', lw=1.6, label='Random 341-Ch Control (20.61%)')
ax1.set_xticks(xa)
ax1.set_xticklabels(ab_lbls, fontsize=8.0, fontweight='bold', rotation=25, ha='right')
ax1.set_ylabel('Centered Logit Shift ||Δ(z - z̄)||_2 / ||z - z̄||_2 (%)')
ax1.set_title('(a) Logit Sensitivity vs. Random Controls')
ax1.legend(loc='upper left', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.2)
ax1.grid(axis='y', alpha=0.35)

# Panel (b): Resolving the Denominator Effect across Horizons
k7_ph = ab["mean_ablations"]["MeanAblate_K7"]["per_horizon"]
raw_l2_k7 = [k7_ph[h]["raw_logit_l2_pct"] for h in horizons]
cent_l2_k7 = [k7_ph[h]["centered_logit_l2_pct"] for h in horizons]
rms_k7_scaled = [k7_ph[h]["abs_logit_rms_shift"] * 1000.0 for h in horizons]
base_rms_scaled = [ab["baseline"]["per_horizon"][h]["logit_rms"] * 200.0 for h in horizons]

xh = np.arange(len(horizons))
ax2.plot(xh, raw_l2_k7, marker='o', lw=2.4, markersize=6.5, color='#D97706', label='Uncentered ||Δz||/||z|| (%) [Peaks at 15m]')
ax2.plot(xh, cent_l2_k7, marker='s', lw=2.4, markersize=6.5, color='#4F46E5', label='Centered ||Δ(z-z̄)||/||z-z̄|| (%) [Normed]')
ax2.plot(xh, rms_k7_scaled, marker='^', lw=2.4, markersize=6.5, color='#0F766E', label='RMS(Δz) (×1000) [Monotonic Decay]')
ax2.plot(xh, base_rms_scaled, marker='x', lw=1.8, markersize=6.5, linestyle='--', color='#64748B', label='Baseline ||z||_RMS (×200) [Min at 15m]')
ax2.set_xticks(xh)
ax2.set_xticklabels(horizons, fontweight='bold')
ax2.set_ylabel('Perturbation (%) / Scaled RMS Units')
ax2.set_title('(b) 15m Logit Denominator Effect (K=7)')
ax2.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.0)
ax2.grid(True, alpha=0.35)

plt.subplots_adjust(wspace=0.28)
plt.tight_layout()
fig.savefig("papers/figures/fig4_kernel_ablation.png", dpi=300, bbox_inches='tight', pad_inches=0.08)
plt.close()

# =========================================================================
# Figure 5: Non-Overlapping Contiguous Backtest & Frozen 2024 Policy OOS
# =========================================================================
print("Rendering Figure 5 with High-Visibility Legends and Labels...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=300)

wf_tau1 = audit["frozen_2024_policy_oos_evaluation"]["walk_forward_weights"]["fixed_tau_1sigma_all_horizons"]
h_plot = ["1m", "3m", "5m", "15m", "30m", "60m"]
be_24 = [wf_tau1[h]["2024"]["breakeven_one_way_bps_state_hold"] for h in h_plot]
be_25 = [wf_tau1[h]["2025"]["breakeven_one_way_bps_state_hold"] for h in h_plot]
be_26 = [wf_tau1[h]["2026"]["breakeven_one_way_bps_state_hold"] for h in h_plot]

xp = np.arange(len(h_plot))
wp = 0.25
ax1.bar(xp - wp, be_24, wp, label='2024 State-Hold Breakeven (bps)', color='#0284C7', edgecolor='#0F172A', lw=0.7)
ax1.bar(xp, be_25, wp, label='2025 State-Hold Breakeven (bps)', color='#0D9488', edgecolor='#0F172A', lw=0.7)
ax1.bar(xp + wp, be_26, wp, label='2026 State-Hold Breakeven (bps)', color='#7C3AED', edgecolor='#0F172A', lw=0.7)
ax1.axhline(0.0, color='black', lw=1.0)
ax1.axhline(1.5, color='#E11D48', linestyle='--', lw=1.5, label='Maker/Midpoint Cost (1.5 bps)')
ax1.set_xticks(xp)
ax1.set_xticklabels(h_plot, fontweight='bold')
ax1.set_ylabel('Breakeven One-Way Cost (bps)')
ax1.set_title('(a) Non-Overlapping Breakeven Cost (τ=1.0σ)')
ax1.legend(loc='lower left', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.4)
ax1.grid(axis='y', alpha=0.35)

# Panel (b): Frozen 2024 Selected Policy vs Fixed 3m
cost_bps = [0.0, 1.5, 3.0, 5.0]
cost_keys = ["0.0bps_oneway", "1.5bps_oneway", "3.0bps_oneway", "5.0bps_oneway"]

fpol_wf = audit["frozen_2024_policy_oos_evaluation"]["walk_forward_weights"]["frozen_2024_optimal_policy"]["yearly_performance"]
sr_f24 = [fpol_wf["2024"]["cost_grid"][ck]["annualized_sharpe_state_hold"] for ck in cost_keys]
sr_f25 = [fpol_wf["2025"]["cost_grid"][ck]["annualized_sharpe_state_hold"] for ck in cost_keys]
sr_f26 = [fpol_wf["2026"]["cost_grid"][ck]["annualized_sharpe_state_hold"] for ck in cost_keys]
sr_3m_26 = [wf_tau1["3m"]["2026"]["cost_grid"][ck]["annualized_sharpe_state_hold"] for ck in cost_keys]

ax2.plot(cost_bps, sr_f24, marker='o', lw=2.4, markersize=7.0, color='#0284C7', label='Frozen 2024 (Selection: SR=+4.40 @ 0bp)')
ax2.plot(cost_bps, sr_f25, marker='s', lw=2.4, markersize=7.0, color='#0D9488', label='Frozen on 2025 (SR=+1.01 @ 0bp)')
ax2.plot(cost_bps, sr_f26, marker='^', lw=2.4, markersize=7.0, color='#D97706', label='Frozen on 2026 (SR=-2.01 @ 0bp)')
ax2.plot(cost_bps, sr_3m_26, marker='D', lw=2.0, markersize=6.5, linestyle='--', color='#7C3AED', label='2026 3m (τ=1.0σ: SR=+3.56 @ 0bp)')
ax2.axhline(0.0, color='black', linestyle='--', lw=1.2, label='Zero Net Sharpe Boundary')
ax2.set_xlabel('One-Way Cost: Spread + Fee + Slippage (bps)')
ax2.set_ylabel('Annualized Net Sharpe Ratio')
ax2.set_title('(b) Frozen 2024 Policy OOS Transfer (2024–2026)')
ax2.legend(loc='lower left', frameon=True, framealpha=0.95, edgecolor='#CBD5E1', fontsize=8.0)
ax2.grid(True, alpha=0.35)

plt.subplots_adjust(wspace=0.28)
plt.tight_layout()
fig.savefig("papers/figures/fig5_slippage_friction_curve.png", dpi=300, bbox_inches='tight', pad_inches=0.08)
plt.close()

print("🏆 All 5 Ultra-Clean High-Visibility Academic Figures Rendered at 300 DPI!")
