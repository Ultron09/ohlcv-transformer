"""
⚡ ULTRON Systems // 100% Deterministic Empirical Figure Generator (300 DPI)
Zero synthetic data. Reads directly from:
- logs/pretraining_telemetry_verified.json (855 real logged pre-training steps)
- logs/oos_evaluation_results.json (95,040-window 27-shard OOS benchmark)
- logs/tier1_verified_audit.json (Multi-epoch, Frobenius drift, 7-horizon ablation, causal backtest)
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

os.makedirs("papers/figures", exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 9.5
mpl.rcParams['axes.labelsize'] = 10
mpl.rcParams['axes.titlesize'] = 11
mpl.rcParams['xtick.labelsize'] = 8.5
mpl.rcParams['ytick.labelsize'] = 8.5
mpl.rcParams['legend.fontsize'] = 8
mpl.rcParams['figure.titlesize'] = 12

with open("logs/pretraining_telemetry_verified.json") as f:
    pre_data = json.load(f)

with open("logs/oos_evaluation_results.json") as f:
    oos_27 = json.load(f)

with open("logs/tier1_verified_audit.json") as f:
    audit = json.load(f)

# =========================================================================
# Figure 1: REAL Empirical Pre-Training Telemetry (855 Logged Steps)
# =========================================================================
print("Rendering Figure 1 from real pretraining_telemetry_verified.json (855 steps)...")
records = pre_data["records"]
steps = np.array([r["step"] for r in records])
t_loss = np.array([r["total_loss"] for r in records])
d_acc = np.array([r["dir_acc_total"] for r in records])

# Compute strictly causal 25-point moving average for trend visibility alongside raw points
def causal_sma(arr, w=25):
    out = np.zeros_like(arr, dtype=np.float64)
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        out[i] = np.mean(arr[lo:i+1])
    return out

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), dpi=300)

ax1.scatter(steps, t_loss, color='#94A3B8', s=6, alpha=0.45, label='Raw Batch Telemetry (n=855)')
ax1.plot(steps, causal_sma(t_loss, 25), color='#0F766E', lw=1.8, label='25-Log Rolling Mean')
ax1.axvline(5010, color='#64748B', linestyle=':', lw=1.0, label='Epoch 1/2 Boundary (Step 5,010)')
ax1.axvline(10020, color='#475569', linestyle='--', lw=1.0, label='Epoch 2/3 Boundary (Step 10,020)')
ax1.axhline(0.3466, color='#E11D48', linestyle='-.', lw=1.1, label='Random BCE Floor (0.5 ln 2 = 0.3466)')
ax1.set_xlabel('Pre-Training Optimization Step (Steps 320 – 15,030)')
ax1.set_ylabel('Total Joint Loss (Huber + 0.5 BCE)')
ax1.set_title('(a) Empirical Loss Trajectory & Variance Contraction')
ax1.set_ylim(0.315, 0.370)
ax1.legend(loc='upper right', frameon=True)
ax1.grid(True, alpha=0.3)

ax2.scatter(steps, d_acc, color='#93C5FD', s=6, alpha=0.45, label='Raw Batch Accuracy (n=855)')
ax2.plot(steps, causal_sma(d_acc, 25), color='#1D4ED8', lw=1.8, label='25-Log Rolling Mean (53.2% Mean)')
ax2.axvline(5010, color='#64748B', linestyle=':', lw=1.0)
ax2.axvline(10020, color='#475569', linestyle='--', lw=1.0)
ax2.axhline(50.0, color='#E11D48', linestyle='-.', lw=1.1, label='Martingale Null (50.0%)')
ax2.set_xlabel('Pre-Training Optimization Step (Steps 320 – 15,030)')
ax2.set_ylabel('Directional Accuracy (%) across 7 Horizons')
ax2.set_title('(b) Empirical Multi-Horizon Directional Accuracy')
ax2.set_ylim(35.0, 78.0)
ax2.legend(loc='upper right', frameon=True)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig("papers/figures/fig1_pretraining_curves.png", dpi=300, bbox_inches='tight', pad_inches=0.1)
plt.close()

# =========================================================================
# Figure 2: 27-Shard OOS Benchmark + Epoch 1/2/3 Progression vs Baselines
# =========================================================================
print("Rendering Figure 2 from real OOS benchmark & Epoch progression...")
horizons = ["1m", "3m", "5m", "15m", "30m", "60m", "1d"]
acc_2024 = [oos_27["static_oos_zero_shot"]["2024"]["metrics"]["per_horizon"][h]["dir_acc"] for h in horizons]
acc_2025 = [oos_27["static_oos_zero_shot"]["2025"]["metrics"]["per_horizon"][h]["dir_acc"] for h in horizons]
acc_2026 = [oos_27["static_oos_zero_shot"]["2026"]["metrics"]["per_horizon"][h]["dir_acc"] for h in horizons]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), dpi=300)

x = np.arange(len(horizons))
w = 0.25
ax1.bar(x - w, acc_2024, w, label='2024 OOS (42,240 win)', color='#0284C7', edgecolor='black', lw=0.5)
ax1.bar(x, acc_2025, w, label='2025 OOS (42,240 win)', color='#0D9488', edgecolor='black', lw=0.5)
ax1.bar(x + w, acc_2026, w, label='2026 OOS (10,560 win)', color='#D97706', edgecolor='black', lw=0.5)
ax1.axhline(50.0, color='#E11D48', linestyle='--', lw=1.2, label='Random Walk Null (50.0%)')
ax1.set_xticks(x)
ax1.set_xticklabels(horizons)
ax1.set_ylim(46.0, 56.0)
ax1.set_ylabel('Directional Accuracy (%)')
ax1.set_title('(a) 95,040-Window Zero-Shot OOS Accuracy by Horizon')
ax1.legend(loc='upper right', frameon=True)
ax1.grid(axis='y', alpha=0.3)

# Panel (b): Epoch 1 vs Epoch 2 vs Epoch 3 vs Baselines (2024 OOS Cohort)
models_lbl = ["Always\nLong", "1-Bar\nMom", "EMA\n12/26", "5-Bar\nRev", "Conformer\nEpoch 1", "Conformer\nEpoch 2", "Conformer\nEpoch 3"]
raw_vals = [
    audit["quantitative_baselines_oos"]["2024"]["Always_Long_Drift"]["overall_raw_dir_acc"],
    audit["quantitative_baselines_oos"]["2024"]["Momentum_1Bar"]["overall_raw_dir_acc"],
    audit["quantitative_baselines_oos"]["2024"]["EMA_12_26_Crossover"]["overall_raw_dir_acc"],
    audit["quantitative_baselines_oos"]["2024"]["MeanReversion_5Bar"]["overall_raw_dir_acc"],
    audit["multi_checkpoint_oos_audit"]["epoch1"]["2024"]["overall_raw_dir_acc"],
    audit["multi_checkpoint_oos_audit"]["epoch2"]["2024"]["overall_raw_dir_acc"],
    audit["multi_checkpoint_oos_audit"]["epoch3"]["2024"]["overall_raw_dir_acc"]
]
nz_vals = [
    audit["quantitative_baselines_oos"]["2024"]["Always_Long_Drift"]["overall_nonzero_dir_acc"],
    audit["quantitative_baselines_oos"]["2024"]["Momentum_1Bar"]["overall_nonzero_dir_acc"],
    audit["quantitative_baselines_oos"]["2024"]["EMA_12_26_Crossover"]["overall_nonzero_dir_acc"],
    audit["quantitative_baselines_oos"]["2024"]["MeanReversion_5Bar"]["overall_nonzero_dir_acc"],
    audit["multi_checkpoint_oos_audit"]["epoch1"]["2024"]["overall_nonzero_dir_acc"],
    audit["multi_checkpoint_oos_audit"]["epoch2"]["2024"]["overall_nonzero_dir_acc"],
    audit["multi_checkpoint_oos_audit"]["epoch3"]["2024"]["overall_nonzero_dir_acc"]
]
xb = np.arange(len(models_lbl))
ax2.bar(xb - 0.18, raw_vals, 0.35, label='Raw Directional Acc (%)', color='#1E3A8A', edgecolor='black', lw=0.5)
ax2.bar(xb + 0.18, nz_vals, 0.35, label='Non-Zero Strict Acc (%)', color='#38BDF8', edgecolor='black', lw=0.5)
ax2.axhline(50.0, color='#E11D48', linestyle='--', lw=1.2)
ax2.set_xticks(xb)
ax2.set_xticklabels(models_lbl, fontsize=7.5)
ax2.set_ylim(48.0, 53.2)
ax2.set_ylabel('7-Horizon Mean Accuracy (%)')
ax2.set_title('(b) Epoch Progression vs. Classical Baselines (2024 OOS)')
ax2.legend(loc='upper left', frameon=True)
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
fig.savefig("papers/figures/fig2_oos_directional_accuracy.png", dpi=300, bbox_inches='tight', pad_inches=0.1)
plt.close()

# =========================================================================
# Figure 3: Exact Frobenius Weight Drift & Walk-Forward ROC-AUC / IC Transfer
# =========================================================================
print("Rendering Figure 3 from real Frobenius weight drift & walk-forward telemetry...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), dpi=300)

modules = ["Return\nHead", "Conformer\nBackbone", "Directional\nHead", "Inception\nTokenizer"]
mod_keys = ["return_regression_head", "norms_and_aux", "directional_class_head", "inception_tokenizer"]

drift_ep1_ep2 = [audit["weight_drift_frobenius_audit"]["epoch1_to_epoch2"]["by_module"][k]["rel_frobenius_pct"] for k in mod_keys]
drift_ep2_ep3 = [audit["weight_drift_frobenius_audit"]["epoch2_to_epoch3"]["by_module"][k]["rel_frobenius_pct"] for k in mod_keys]
drift_wf24 = [audit["weight_drift_frobenius_audit"]["epoch3_to_wf2024"]["by_module"][k]["rel_frobenius_pct"] for k in mod_keys]
drift_wf25 = [audit["weight_drift_frobenius_audit"]["epoch3_to_wf2025"]["by_module"][k]["rel_frobenius_pct"] for k in mod_keys]

xm = np.arange(len(modules))
wm = 0.2
ax1.bar(xm - 1.5*wm, drift_ep1_ep2, wm, label='Pre-Train Ep1→Ep2 (10.00% Global)', color='#64748B', edgecolor='black', lw=0.5)
ax1.bar(xm - 0.5*wm, drift_ep2_ep3, wm, label='Pre-Train Ep2→Ep3 (5.73% Global)', color='#94A3B8', edgecolor='black', lw=0.5)
ax1.bar(xm + 0.5*wm, drift_wf24, wm, label='Walk-Forward Ep3→WF24 (0.54% Global)', color='#0EA5E9', edgecolor='black', lw=0.5)
ax1.bar(xm + 1.5*wm, drift_wf25, wm, label='Walk-Forward Ep3→WF25 (0.79% Global)', color='#0F766E', edgecolor='black', lw=0.5)
ax1.set_yscale('log')
ax1.set_xticks(xm)
ax1.set_xticklabels(modules)
ax1.set_ylabel('Relative Frobenius Drift ||ΔW||_F / ||W||_F (%)')
ax1.set_title('(a) Layer-Wise Parameter Drift Hierarchy (Log Scale)')
ax1.legend(loc='upper left', frameon=True, fontsize=7.5)
ax1.grid(True, which="both", alpha=0.3)

# Panel (b): 2025 OOS ROC-AUC across Checkpoints (Epoch 1, Epoch 2, Epoch 3, WF-2024, WF-2025)
ckpts = ["Epoch 1\n(Zero-Shot)", "Epoch 2\n(Zero-Shot)", "Epoch 3\n(Zero-Shot)", "WF-2024\n(Online)", "WF-2025\n(Online)"]
ck_keys = ["epoch1", "epoch2", "epoch3", "wf2024", "wf2025"]
aucs_2025 = [audit["multi_checkpoint_oos_audit"][k]["2025"]["overall_roc_auc"] for k in ck_keys]
aucs_2024 = [audit["multi_checkpoint_oos_audit"][k]["2024"]["overall_roc_auc"] for k in ck_keys]

xc = np.arange(len(ckpts))
ax2.plot(xc, aucs_2024, marker='o', lw=2.0, color='#1D4ED8', label='2024 OOS Mean ROC-AUC')
ax2.plot(xc, aucs_2025, marker='s', lw=2.0, color='#0D9488', linestyle='--', label='2025 OOS Mean ROC-AUC')
ax2.axhline(0.5000, color='#E11D48', linestyle=':', lw=1.2, label='Random Classifier (0.5000)')
ax2.set_xticks(xc)
ax2.set_xticklabels(ckpts, fontsize=8)
ax2.set_ylim(0.508, 0.520)
ax2.set_ylabel('7-Horizon Mean ROC-AUC')
ax2.set_title('(b) Out-of-Sample ROC-AUC Across Checkpoints')
ax2.legend(loc='lower right', frameon=True)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig("papers/figures/fig3_walk_forward_comparison.png", dpi=300, bbox_inches='tight', pad_inches=0.1)
plt.close()

# =========================================================================
# Figure 4: Mechanistic Inception Kernel Ablation (Continuous L2 & Accuracy)
# =========================================================================
print("Rendering Figure 4 from real 7-horizon mechanistic kernel ablation...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), dpi=300)

ab_branches = ["Mask_K3", "Mask_K7", "Mask_K15", "Mask_K31", "Mask_K63", "Mask_K127", "Mask_Micro_K3_K7", "Mask_Meso_K15_K31", "Mask_Macro_K63_K127"]
ab_labels = ["K=3", "K=7", "K=15", "K=31", "K=63", "K=127", "Micro\n(3,7)", "Meso\n(15,31)", "Macro\n(63,127)"]

logit_l2_1m = [audit["mechanistic_kernel_ablation_7h"]["ablations"][b]["per_horizon"]["1m"]["logit_l2_perturbation_pct"] for b in ab_branches]
logit_l2_15m = [audit["mechanistic_kernel_ablation_7h"]["ablations"][b]["per_horizon"]["15m"]["logit_l2_perturbation_pct"] for b in ab_branches]
logit_l2_1d = [audit["mechanistic_kernel_ablation_7h"]["ablations"][b]["per_horizon"]["1d"]["logit_l2_perturbation_pct"] for b in ab_branches]

xa = np.arange(len(ab_labels))
wa = 0.26
ax1.bar(xa - wa, logit_l2_1m, wa, label='1m Horizon Logit L2 Shift (%)', color='#0284C7', edgecolor='black', lw=0.5)
ax1.bar(xa, logit_l2_15m, wa, label='15m Horizon Logit L2 Shift (%)', color='#F59E0B', edgecolor='black', lw=0.5)
ax1.bar(xa + wa, logit_l2_1d, wa, label='1d Horizon Logit L2 Shift (%)', color='#10B981', edgecolor='black', lw=0.5)
ax1.set_xticks(xa)
ax1.set_xticklabels(ab_labels, fontsize=7.5)
ax1.set_ylabel('Relative Logit Perturbation ||Δz||_2 / ||z||_2 (%)')
ax1.set_title('(a) Continuous Logit Sensitivity by Receptive Field')
ax1.legend(loc='upper left', frameon=True)
ax1.grid(axis='y', alpha=0.3)

# Panel (b): Return Prediction L2 Shift (%) vs Mean Logit L2 Shift (%)
mean_l2_z = [audit["mechanistic_kernel_ablation_7h"]["ablations"][b]["mean_logit_l2_perturbation_pct"] for b in ab_branches]
mean_l2_r = [audit["mechanistic_kernel_ablation_7h"]["ablations"][b]["mean_return_l2_perturbation_pct"] for b in ab_branches]

ax2.bar(xa - 0.18, mean_l2_z, 0.35, label='Mean Logit L2 Shift (%)', color='#4F46E5', edgecolor='black', lw=0.5)
ax2.bar(xa + 0.18, mean_l2_r, 0.35, label='Mean Return Forecast L2 Shift (%)', color='#E11D48', edgecolor='black', lw=0.5)
ax2.set_xticks(xa)
ax2.set_xticklabels(ab_labels, fontsize=7.5)
ax2.set_ylabel('7-Horizon Mean Relative L2 Perturbation (%)')
ax2.set_title('(b) Dual-Head Perturbation Magnitude Under Masking')
ax2.legend(loc='upper left', frameon=True)
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
fig.savefig("papers/figures/fig4_kernel_ablation.png", dpi=300, bbox_inches='tight', pad_inches=0.1)
plt.close()

# =========================================================================
# Figure 5: Strictly Causal Chronological Execution Backtest & Hurdle Filtering
# =========================================================================
print("Rendering Figure 5 from real causal chronological backtest...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), dpi=300)

taus_lbl = ["0.0σ\n(100% Trd)", "0.5σ\n(~55% Trd)", "1.0σ\n(~20% Trd)", "1.5σ\n(~5% Trd)", "2.0σ\n(~1% Trd)"]
tau_keys = ["tau_0.0sigma", "tau_0.5sigma", "tau_1.0sigma", "tau_1.5sigma", "tau_2.0sigma"]

# Panel (a): 2025 60m & 2026 15m Breakeven Fee Capacitance (bps) vs Confidence Hurdle
be_2025_60m = [audit["causal_chronological_backtest"]["2025"]["60m"][tk]["breakeven_fee_bps"] for tk in tau_keys]
be_2026_15m = [audit["causal_chronological_backtest"]["2026"]["15m"][tk]["breakeven_fee_bps"] for tk in tau_keys]
be_2024_5m  = [audit["causal_chronological_backtest"]["2024"]["5m"][tk]["breakeven_fee_bps"] for tk in tau_keys]

xt = np.arange(len(taus_lbl))
ax1.plot(xt, be_2025_60m, marker='o', lw=2.0, color='#0D9488', label='2025 60m Horizon Breakeven Fee')
ax1.plot(xt, be_2026_15m, marker='s', lw=2.0, color='#2563EB', label='2026 15m Horizon Breakeven Fee')
ax1.plot(xt, be_2024_5m, marker='^', lw=2.0, color='#D97706', label='2024 5m Horizon Breakeven Fee')
ax1.axhline(1.0, color='#E11D48', linestyle='--', lw=1.2, label='Institutional Prime Fee (1.0 bps)')
ax1.set_xticks(xt)
ax1.set_xticklabels(taus_lbl, fontsize=8)
ax1.set_ylabel('Breakeven One-Way Fee Capacitance (bps)')
ax1.set_title('(a) Causal Confidence Hurdle (τ) vs. Breakeven Fee')
ax1.legend(loc='upper left', frameon=True)
ax1.grid(True, alpha=0.3)

# Panel (b): Net Post-Friction Sharpe Ratio across Slippage Grid (0, 1, 2, 5 bps)
bps_grid = [0.0, 1.0, 2.0, 5.0]
bps_keys = ["0.0bps", "1.0bps", "2.0bps", "5.0bps"]

sh_2025_1d_t0 = [audit["causal_chronological_backtest"]["2025"]["1d"]["tau_0.0sigma"]["slippage_grid"][bk]["sharpe"] for bk in bps_keys]
sh_2025_60m_t15 = [audit["causal_chronological_backtest"]["2025"]["60m"]["tau_1.5sigma"]["slippage_grid"][bk]["sharpe"] for bk in bps_keys]
sh_2024_5m_t20 = [audit["causal_chronological_backtest"]["2024"]["5m"]["tau_2.0sigma"]["slippage_grid"][bk]["sharpe"] for bk in bps_keys]
sh_2026_15m_t20 = [audit["causal_chronological_backtest"]["2026"]["15m"]["tau_2.0sigma"]["slippage_grid"][bk]["sharpe"] for bk in bps_keys]

ax2.plot(bps_grid, sh_2024_5m_t20, marker='^', lw=2.0, color='#D97706', label='2024 5m (τ=2.0σ, 99.3% Turn. Saved)')
ax2.plot(bps_grid, sh_2025_1d_t0, marker='o', lw=2.0, color='#1D4ED8', label='2025 1d (Unfiltered τ=0.0σ)')
ax2.plot(bps_grid, sh_2025_60m_t15, marker='s', lw=2.0, color='#0D9488', label='2025 60m (τ=1.5σ, 94.4% Turn. Saved)')
ax2.plot(bps_grid, sh_2026_15m_t20, marker='D', lw=2.0, color='#7C3AED', label='2026 15m (τ=2.0σ, 98.9% Turn. Saved)')
ax2.axhline(0.0, color='black', linestyle='--', lw=1.1, label='Breakeven Sharpe (0.0)')
ax2.set_xlabel('One-Way Execution Slippage / Fee (Basis Points)')
ax2.set_ylabel('Annualized Net Sharpe Ratio (Causal Chronological)')
ax2.set_title('(b) Post-Friction Net Sharpe Survival Under Hurdle')
ax2.legend(loc='lower left', frameon=True, fontsize=7.5)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig("papers/figures/fig5_slippage_friction_curve.png", dpi=300, bbox_inches='tight', pad_inches=0.1)
plt.close()

print("✅ All 5 deterministic empirical figures rendered at 300 DPI!")

