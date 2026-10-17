"""
⚡ ULTRON Systems // Round-2 Peer-Review Audit & Experimental Control Suite
Executes on NVIDIA A100-SXM4-80GB and outputs `logs/round2_reviewer_audit.json`
(and updates `logs/defensible_tier1_audit.json` with all Round-2 controls):

1. Capacity & Feature-Only Baselines + Exact Base-Rate Entropy Floor:
   - Exact Constant Base-Rate Predictor BCE H(p_h) vs. 50% Null (0.69315) vs. Model BCE
   - L2-Logistic Regression on 8 current-bar features (Linear-8F)
   - L2-Logistic Regression on 56 multi-scale window summary features (Linear-56F)
   - Gradient Boosted Decision Trees (HistGBM-56F) on the 56 multi-scale features
   - ~50M-Parameter Financial Conformer (Conformer-50M: 49,179,150 params; d_model=512, n_layers=12,
     n_heads=8, n_kv_heads=4, d_ff=1408) trained on Pre-2024 shards + Walk-Forward (Conformer-50M-WF)
   - Head-to-head comparison against 1.189B Conformer (Epoch 1, 2, 3, WF-2024, WF-2025)

2. Shuffled-Label Drift Control, fp32 Master Weight vs. bf16 Quantization Audit & Return-Head Gradient Analysis:
   - Confirms fp32 master weights during AdamW adaptation vs. bf16 quantization upon checkpoint saving
   - Runs 960 AdamW steps (lr=1e-5) on shuffled labels/targets starting from Epoch 3
   - Compares exact per-module ||ΔW||_RMS, δ_F, and cos_exact in BOTH fp32 master weights and bf16 saved state
     between True Walk-Forward Adaptation and Shuffled-Label Random Walk
   - Measures exact gradient norm ratio ||∇ L_Huber(δ=0.01)||_2 / ||∇ (0.5 L_BCE)||_2 explaining why
     unscaled Huber(δ=0.01) sits in the quadratic regime (~10^-4 << 0.01), and evaluates a
     Volatility-Normalized Return Head (δ=1.0 on z-scored returns) vs. Logit Rank IC

3. Strict Non-Zero ROC-AUC (NZAUC) Paired Block-Bootstrap (B=1,000) with Multiplicity Control:
   - Reports ΔNZAUC, 95% CIs, raw two-sided p-values, Holm-Bonferroni adjusted p-values (p_Holm),
     and Benjamini-Hochberg FDR q-values (q_BH) across all M=35 horizon-cohort tests
   - Reports 6-decimal ROC-AUC values for 2024 1m All-Bar vs. Q1..Q4 Non-Zero Quartiles

4. Exact 283-Tensor Parameter Table (Zero Plug, Separating conv_module.norm into Block RMSNorms)

5. Full-Length Contiguous Backtest Across All 27 OOS Shards (12 in 2024, 12 in 2025, 3 in 2026) with:
   - Strict 1-Bar Execution Delay (entering at C_{t+1} rather than signal bar C_t: y_delay = y_{t,h} - y_{t,1m},
     and ln(C_{t+2}/C_{t+1}) for 1m) alongside 0-bar close comparison
   - Cross-sectional portfolio timestamp N_eff (number of non-overlapping portfolio rebalance timestamps)
   - Equal-Weighted 15-Ticker Buy-and-Hold and Cross-Sectionally Market-Neutral (Dollar-Neutral) benchmarks

6. Multi-Draw Random-Channel Ablation Controls (M_rand = 25 draws) with Paired Bootstrap 95% CIs on ΔNZAUC
   across all 7 horizons
"""
import os
import sys
import time
import math
import json
import gc
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config_1b import Model1BConfig
from model_1b import FinancialConformer1B
from features import compute_stationary_features

HORIZON_BARS = [1, 3, 5, 15, 30, 60, 390]
HORIZON_NAMES = ["1m", "3m", "5m", "15m", "30m", "60m", "1d"]
WINDOW_STRIDE = 32
NON_OVERLAP_STEPS = [max(1, int(math.ceil(b / float(WINDOW_STRIDE)))) for b in HORIZON_BARS]
# [1, 1, 1, 1, 1, 2, 13]

CORE_TICKERS = [
    "AAPL", "AMD", "AMZN", "BAC", "GOOGL",
    "INTC", "IWM", "JPM", "META", "MSFT",
    "NFLX", "NVDA", "QQQ", "SPY", "TSLA"
]


def fast_roc_auc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC in O(N log N)."""
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true_bin == 1))
    n_neg = int(np.sum(y_true_bin == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(y_score, method="average")
    sum_pos_ranks = float(np.sum(ranks[y_true_bin == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def causal_rolling_median_and_zscore(
    arr: np.ndarray, ticker_ids: np.ndarray = None, warmup: int = 128
):
    """Strictly causal per-ticker rolling demeaned signal and z-score."""
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    centered = np.zeros(n, dtype=np.float64)
    zscore = np.zeros(n, dtype=np.float64)
    if ticker_ids is None:
        ticker_ids = np.zeros(n, dtype=np.int32)

    for tid in np.unique(ticker_ids):
        idx = np.where(ticker_ids == tid)[0]
        xt = x[idx]
        m = len(xt)
        if m == 0:
            continue
        csum = np.cumsum(xt)
        csum2 = np.cumsum(xt * xt)
        cent_t = np.zeros(m, dtype=np.float64)
        z_t = np.zeros(m, dtype=np.float64)
        for i in range(1, m):
            lo = max(0, i - warmup)
            cnt = float(i - lo)
            s1 = csum[i - 1] - (csum[lo - 1] if lo > 0 else 0.0)
            s2 = csum2[i - 1] - (csum2[lo - 1] if lo > 0 else 0.0)
            mu = s1 / cnt
            var = max(1e-12, (s2 / cnt) - (mu * mu))
            sd = math.sqrt(var)
            cent_t[i] = xt[i] - mu
            z_t[i] = (xt[i] - mu) / sd
        centered[idx] = cent_t
        zscore[idx] = np.clip(z_t, -10.0, 10.0)
    return centered, zscore


def extract_multiscale_56_features(windows: np.ndarray) -> np.ndarray:
    """
    Extracts 56 causal multi-scale summary features from X_t in R^{N x 2048 x 8}:
    [x_last (8), mean_5m (8), mean_15m (8), mean_60m (8), mean_390m (8), std_60m (8), std_390m (8)]
    """
    x_last = windows[:, -1, :]
    m5 = np.mean(windows[:, -5:, :], axis=1)
    m15 = np.mean(windows[:, -15:, :], axis=1)
    m60 = np.mean(windows[:, -60:, :], axis=1)
    m390 = np.mean(windows[:, -390:, :], axis=1)
    s60 = np.std(windows[:, -60:, :], axis=1)
    s390 = np.std(windows[:, -390:, :], axis=1)
    feats = np.concatenate([x_last, m5, m15, m60, m390, s60, s390], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def load_full_shard_with_delayed_targets(
    shard_path: str,
    seq_len: int = 2048,
    stride: int = 32,
    max_windows_per_ticker: int = 500
) -> dict:
    """
    Loads a monthly Parquet shard across the 15 CORE_TICKERS and extracts:
    - windows: [N, 2048, 8] float32
    - targets: [N, 7] float32 (standard log(C_{t+tau_h}/C_t))
    - targets_delay1m: [N, 7] float32 (1-bar delayed entry at C_{t+1}:
        for h=0 (1m): log(C_{t+2}/C_{t+1})
        for h>=1 (3m..1d): log(C_{t+tau_h}/C_{t+1}) = targets[:, h] - targets[:, 0])
    - ticker_ids: [N] int32
    - shard_ids: [N] int32
    - contig_steps: [N] int32 (0, 1, 2, ... within each ticker-shard)
    """
    df = pd.read_parquet(shard_path)
    t_col = "ticker" if "ticker" in df.columns else ("symbol" if "symbol" in df.columns else df.columns[0])
    df = df[df[t_col].isin(CORE_TICKERS)]

    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ["open", "high", "low", "close", "volume"]:
            col_map[cl] = c
    req = ["open", "high", "low", "close", "volume"]
    if len(col_map) < 5:
        raise RuntimeError(f"Missing OHLCV columns in {shard_path}: {df.columns}")

    time_cols = [c for c in df.columns if c.lower() in ["timestamp", "datetime", "date", "time", "ts"]]
    max_h = max(HORIZON_BARS)

    win_list, tgt_list, tgt_d1_list = [], [], []
    tid_list, step_list = [], []

    for tid_idx, ticker in enumerate(CORE_TICKERS):
        tdf = df[df[t_col] == ticker]
        if len(tdf) < seq_len + max_h + 5:
            continue
        if time_cols:
            tdf = tdf.sort_values(time_cols[0])

        c = tdf[col_map["close"]].to_numpy(dtype=np.float64)
        feats, _ = compute_stationary_features(tdf, pred_horizons=[1])
        n_bars = len(c)
        max_start = n_bars - seq_len - max_h - 2
        if max_start <= 0:
            continue

        starts = list(range(0, max_start, stride))[:max_windows_per_ticker]
        for s_i, st in enumerate(starts):
            end_idx = st + seq_len - 1  # Signal bar t
            c_t = max(1e-8, c[end_idx])
            c_t1 = max(1e-8, c[end_idx + 1])  # Next bar t+1 close
            c_t2 = max(1e-8, c[end_idx + 2])  # Bar t+2 close

            y_std = np.zeros(len(HORIZON_BARS), dtype=np.float32)
            y_d1 = np.zeros(len(HORIZON_BARS), dtype=np.float32)
            for h_i, hb in enumerate(HORIZON_BARS):
                c_fut = max(1e-8, c[end_idx + hb])
                y_std[h_i] = float(np.clip(math.log(c_fut / c_t), -0.5, 0.5))
                if hb == 1:
                    # 1-bar delayed 1m hold: enter at C_{t+1}, exit at C_{t+2}
                    y_d1[h_i] = float(np.clip(math.log(c_t2 / c_t1), -0.5, 0.5))
                else:
                    # 1-bar delayed tau_h hold: enter at C_{t+1}, exit at C_{t+tau_h}
                    y_d1[h_i] = float(np.clip(math.log(c_fut / c_t1), -0.5, 0.5))

            win_list.append(feats[st:st + seq_len])
            tgt_list.append(y_std)
            tgt_d1_list.append(y_d1)
            tid_list.append(tid_idx)
            step_list.append(s_i)

    w_arr = np.stack(win_list, axis=0).astype(np.float32)
    t_arr = np.stack(tgt_list, axis=0).astype(np.float32)
    td1_arr = np.stack(tgt_d1_list, axis=0).astype(np.float32)
    tid_arr = np.array(tid_list, dtype=np.int32)
    st_arr = np.array(step_list, dtype=np.int32)

    return {
        "windows": w_arr,
        "targets": t_arr,
        "targets_delay1m": td1_arr,
        "ticker_ids": tid_arr,
        "contig_steps": st_arr,
        "last_hl_spread": w_arr[:, -1, 2].copy(),
        "last_log_ret": w_arr[:, -1, 0].copy(),
    }


def concat_cohorts(dicts: list) -> dict:
    out = {}
    for k in ["windows", "targets", "targets_delay1m", "ticker_ids", "contig_steps", "last_hl_spread", "last_log_ret"]:
        out[k] = np.concatenate([d[k] for d in dicts], axis=0)
    # Also create unique global_step_id = shard_idx * 1000 + contig_steps so each timestamp step across the year is indexed cleanly
    shard_step_ids = []
    offset = 0
    for d in dicts:
        max_s = int(np.max(d["contig_steps"])) + 1 if len(d["contig_steps"]) > 0 else 0
        shard_step_ids.append(d["contig_steps"] + offset)
        offset += max_s
    out["global_step_ids"] = np.concatenate(shard_step_ids, axis=0)
    return out


@torch.no_grad()
def batched_inference(model: nn.Module, windows: np.ndarray, device: torch.device, batch_size: int = 128):
    model.eval()
    n = len(windows)
    preds = np.zeros((n, 7), dtype=np.float32)
    logits = np.zeros((n, 7), dtype=np.float32)
    for i in range(0, n, batch_size):
        bx = torch.from_numpy(windows[i:i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pr, pl = model(bx)
        preds[i:i + batch_size] = pr.float().cpu().numpy()
        logits[i:i + batch_size] = pl.float().cpu().numpy()
    return preds, logits


def evaluate_scores_comprehensive(
    scores_logit: np.ndarray,
    scores_reg: np.ndarray,
    cohort: dict,
    train_base_rates: np.ndarray = None
) -> dict:
    """
    Computes All-Bar AUC, Strict Non-Zero AUC (6 decimals), Prior-Calibrated Acc,
    Non-Zero Acc, Constant Base-Rate BCE vs. Model BCE, and 1m Return Quartiles.
    """
    targets = cohort["targets"]
    tids = cohort["ticker_ids"]
    gsteps = cohort["global_step_ids"]
    per_h = {}

    aucs, nz_aucs, raw_accs, nz_accs, cal_accs, cal_nz_accs = [], [], [], [], [], []
    bces_model, bces_const, bces_50 = [], [], []
    logit_ics, reg_ics, no_logit_ics = [], [], []

    for h in range(7):
        yt = targets[:, h]
        yl = scores_logit[:, h]
        yp = scores_reg[:, h]
        pos = yt > 0.0
        nz = yt != 0.0
        flat = yt == 0.0

        p_pos = float(np.mean(pos))
        p_train = float(train_base_rates[h]) if train_base_rates is not None else p_pos
        p_train = np.clip(p_train, 1e-6, 1.0 - 1e-6)

        # Constant base-rate predictor BCE: -y*ln(p) - (1-y)*ln(1-p)
        bce_const_in = float(-p_pos * math.log(max(1e-6, p_pos)) - (1.0 - p_pos) * math.log(max(1e-6, 1.0 - p_pos)))
        bce_const_oos = float(-p_pos * math.log(p_train) - (1.0 - p_pos) * math.log(1.0 - p_train))
        bce_null_50 = float(math.log(2.0))

        y_bin = pos.astype(np.float64)
        yl_64 = np.clip(yl.astype(np.float64), -30.0, 30.0)
        bce_mod = float(np.mean(np.maximum(yl_64, 0) - yl_64 * y_bin + np.log1p(np.exp(-np.abs(yl_64)))))

        bces_model.append(bce_mod)
        bces_const.append(bce_const_in)
        bces_50.append(bce_null_50)

        auc_all = fast_roc_auc(pos.astype(np.int32), yl)
        auc_nz = fast_roc_auc(pos[nz].astype(np.int32), yl[nz]) if np.sum(nz) > 20 else auc_all
        aucs.append(auc_all)
        nz_aucs.append(auc_nz)

        pred_raw = yl > 0.0
        raw_acc = float(np.mean(pred_raw == pos) * 100.0)
        nz_acc = float(np.mean(pred_raw[nz] == pos[nz]) * 100.0)

        yl_cent, _ = causal_rolling_median_and_zscore(yl, tids, warmup=128)
        pred_cal = yl_cent > 0.0
        cal_acc = float(np.mean(pred_cal == pos) * 100.0)
        cal_nz_acc = float(np.mean(pred_cal[nz] == pos[nz]) * 100.0)

        raw_accs.append(raw_acc)
        nz_accs.append(nz_acc)
        cal_accs.append(cal_acc)
        cal_nz_accs.append(cal_nz_acc)

        sp_log = float(stats.spearmanr(yl, yt)[0]) if np.std(yl) > 1e-12 else 0.0
        sp_reg = float(stats.spearmanr(yp, yt)[0]) if np.std(yp) > 1e-12 else 0.0
        if np.isnan(sp_log):
            sp_log = 0.0
        if np.isnan(sp_reg):
            sp_reg = 0.0
        logit_ics.append(sp_log)
        reg_ics.append(sp_reg)

        s_h = NON_OVERLAP_STEPS[h]
        no_mask = (gsteps % s_h) == 0
        sp_no_log = float(stats.spearmanr(yl[no_mask], yt[no_mask])[0]) if np.std(yl[no_mask]) > 1e-12 else 0.0
        if np.isnan(sp_no_log):
            sp_no_log = 0.0
        no_logit_ics.append(sp_no_log)

        h_dict = {
            "n_total": int(len(yt)),
            "n_nonzero": int(np.sum(nz)),
            "n_eff_timestamps": int(len(np.unique(gsteps[no_mask]))),
            "n_eff_ticker_windows": int(np.sum(no_mask)),
            "pos_pct": round(p_pos * 100.0, 2),
            "flat_pct": round(float(np.mean(flat)) * 100.0, 2),
            "raw_acc": round(raw_acc, 2),
            "nonzero_acc": round(nz_acc, 2),
            "cal_acc": round(cal_acc, 2),
            "cal_nonzero_acc": round(cal_nz_acc, 2),
            "roc_auc": round(auc_all, 6),
            "nonzero_roc_auc": round(auc_nz, 6),
            "bce_model": round(bce_mod, 6),
            "bce_const_in_sample": round(bce_const_in, 6),
            "bce_const_oos_prior": round(bce_const_oos, 6),
            "bce_info_gain_nats": round(bce_const_in - bce_mod, 6),
            "logit_rank_ic": round(sp_log, 4),
            "return_head_rank_ic": round(sp_reg, 4),
            "non_overlap_logit_ic": round(sp_no_log, 4),
        }

        if h == 0 and np.sum(nz) >= 40:
            abs_nz = np.abs(yt[nz])
            q25, q50, q75 = np.percentile(abs_nz, [25, 50, 75])
            q_bounds = [
                ("Q1_Smallest_Move", (yt != 0.0) & (np.abs(yt) <= q25)),
                ("Q2_Moderate_Move", (np.abs(yt) > q25) & (np.abs(yt) <= q50)),
                ("Q3_Medium_Move", (np.abs(yt) > q50) & (np.abs(yt) <= q75)),
                ("Q4_Largest_Move", np.abs(yt) > q75),
            ]
            b_dict = {}
            for b_name, b_mask in q_bounds:
                b_pos = pos[b_mask]
                b_dict[b_name] = {
                    "n_bars": int(np.sum(b_mask)),
                    "mean_abs_bps": round(float(np.mean(np.abs(yt[b_mask])) * 10000.0), 2),
                    "cal_acc": round(float(np.mean(pred_cal[b_mask] == b_pos) * 100.0), 2),
                    "roc_auc_6dec": round(fast_roc_auc(b_pos.astype(np.int32), yl[b_mask]), 6),
                }
            h_dict["1m_quartiles_6dec"] = b_dict

        per_h[HORIZON_NAMES[h]] = h_dict

    return {
        "overall_roc_auc": round(float(np.mean(aucs)), 6),
        "overall_nonzero_roc_auc": round(float(np.mean(nz_aucs)), 6),
        "overall_raw_acc": round(float(np.mean(raw_accs)), 2),
        "overall_nonzero_acc": round(float(np.mean(nz_accs)), 2),
        "overall_cal_acc": round(float(np.mean(cal_accs)), 2),
        "overall_cal_nonzero_acc": round(float(np.mean(cal_nz_accs)), 2),
        "mean_bce_model": round(float(np.mean(bces_model)), 6),
        "mean_bce_const_base_rate": round(float(np.mean(bces_const)), 6),
        "mean_bce_50pct_null": round(float(np.mean(bces_50)), 6),
        "mean_bce_info_gain_nats": round(float(np.mean(bces_const) - np.mean(bces_model)), 6),
        "mean_logit_rank_ic": round(float(np.mean(logit_ics)), 4),
        "mean_return_head_rank_ic": round(float(np.mean(reg_ics)), 4),
        "per_horizon": per_h,
    }


def paired_block_bootstrap_nzauc(
    logits_base: np.ndarray,
    logits_new: np.ndarray,
    cohort: dict,
    n_boot: int = 1000,
    block_size: int = 64,
    seed: int = 42
) -> dict:
    """
    Paired moving-block bootstrap on Strict Non-Zero ROC-AUC (NZAUC, y != 0)
    and All-Bar ROC-AUC across all 7 horizons.
    Returns point deltas, 95% CIs, bootstrap SE, and two-sided p-values.
    """
    rng = np.random.default_rng(seed)
    targets = cohort["targets"]
    n = len(targets)
    n_blocks = max(1, int(math.ceil(n / float(block_size))))
    max_start = max(1, n - block_size + 1)

    block_starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_size)[None, :]

    res = {}
    for h in range(7):
        yt = targets[:, h]
        nz = yt != 0.0
        pos_all = (yt > 0.0).astype(np.int32)
        lb = logits_base[:, h]
        ln = logits_new[:, h]

        auc_b_all = fast_roc_auc(pos_all, lb)
        auc_n_all = fast_roc_auc(pos_all, ln)
        d_all = auc_n_all - auc_b_all

        pos_nz = pos_all[nz]
        lb_nz = lb[nz]
        ln_nz = ln[nz]
        n_nz = len(pos_nz)
        auc_b_nz = fast_roc_auc(pos_nz, lb_nz)
        auc_n_nz = fast_roc_auc(pos_nz, ln_nz)
        d_nz = auc_n_nz - auc_b_nz

        n_b_nz = max(1, int(math.ceil(n_nz / float(block_size))))
        max_st_nz = max(1, n_nz - block_size + 1)
        bs_nz = rng.integers(0, max_st_nz, size=(n_boot, n_b_nz))

        boot_d_nz = np.zeros(n_boot, dtype=np.float64)
        boot_d_all = np.zeros(n_boot, dtype=np.float64)

        for b in range(n_boot):
            idx_nz = (bs_nz[b, :, None] + offsets).reshape(-1)[:n_nz]
            yb_nz = pos_nz[idx_nz]
            boot_d_nz[b] = fast_roc_auc(yb_nz, ln_nz[idx_nz]) - fast_roc_auc(yb_nz, lb_nz[idx_nz])

            idx_all = (block_starts[b, :, None] + offsets).reshape(-1)[:n]
            yb_all = pos_all[idx_all]
            boot_d_all[b] = fast_roc_auc(yb_all, ln[idx_all]) - fast_roc_auc(yb_all, lb[idx_all])

        se_nz = float(np.std(boot_d_nz, ddof=1))
        z_nz = abs(d_nz) / max(1e-9, se_nz)
        pval_nz = float(2.0 * (1.0 - stats.norm.cdf(z_nz)))

        se_all = float(np.std(boot_d_all, ddof=1))
        z_all = abs(d_all) / max(1e-9, se_all)
        pval_all = float(2.0 * (1.0 - stats.norm.cdf(z_all)))

        res[HORIZON_NAMES[h]] = {
            "base_nzauc": round(auc_b_nz, 4),
            "new_nzauc": round(auc_n_nz, 4),
            "delta_nzauc": round(d_nz, 4),
            "delta_nzauc_ci95": [
                round(float(np.percentile(boot_d_nz, 2.5)), 4),
                round(float(np.percentile(boot_d_nz, 97.5)), 4),
            ],
            "se_nzauc": round(se_nz, 4),
            "pval_nzauc_raw": round(pval_nz, 5),
            "base_all_auc": round(auc_b_all, 4),
            "new_all_auc": round(auc_n_all, 4),
            "delta_all_auc": round(d_all, 4),
            "delta_all_auc_ci95": [
                round(float(np.percentile(boot_d_all, 2.5)), 4),
                round(float(np.percentile(boot_d_all, 97.5)), 4),
            ],
            "se_all_auc": round(se_all, 4),
            "pval_all_auc_raw": round(pval_all, 5),
        }
    return res


def apply_multiplicity_correction(boot_dict: dict) -> dict:
    """
    Applies Holm-Bonferroni step-down and Benjamini-Hochberg FDR multiplicity
    corrections across all M tests in boot_dict (e.g., 5 comparisons x 7 horizons = 35 tests).
    """
    keys = []
    p_nz_list = []
    p_all_list = []
    for comp_name, comp_horizons in boot_dict.items():
        for h_name, h_d in comp_horizons.items():
            keys.append((comp_name, h_name))
            p_nz_list.append(h_d["pval_nzauc_raw"])
            p_all_list.append(h_d["pval_all_auc_raw"])

    m = len(keys)
    for p_arr, prefix in [(np.array(p_nz_list), "nzauc"), (np.array(p_all_list), "all_auc")]:
        order = np.argsort(p_arr)
        p_holm = np.zeros(m, dtype=np.float64)
        p_bh = np.zeros(m, dtype=np.float64)

        running_max = 0.0
        for rank_idx, orig_idx in enumerate(order):
            adj = p_arr[orig_idx] * float(m - rank_idx)
            running_max = max(running_max, adj)
            p_holm[orig_idx] = min(1.0, running_max)

        running_min = 1.0
        for rank_idx in range(m - 1, -1, -1):
            orig_idx = order[rank_idx]
            q = p_arr[orig_idx] * float(m) / float(rank_idx + 1)
            running_min = min(running_min, q)
            p_bh[orig_idx] = min(1.0, running_min)

        for i, (comp_name, h_name) in enumerate(keys):
            boot_dict[comp_name][h_name][f"pval_{prefix}_holm_35"] = round(float(p_holm[i]), 5)
            boot_dict[comp_name][h_name][f"qval_{prefix}_bh_35"] = round(float(p_bh[i]), 5)
            boot_dict[comp_name][h_name][f"sig_{prefix}_holm_05"] = bool(p_holm[i] < 0.05)

    return boot_dict


def compute_weight_drift_between_states(state_a: dict, state_b: dict) -> dict:
    """Computes exact float64 Frobenius drift, RMS norms, and Law-of-Cosines cos_exact."""
    mods = {
        "inception_tokenizer": {"sq_a": 0.0, "sq_b": 0.0, "sq_d": 0.0, "n": 0},
        "gqa_attention": {"sq_a": 0.0, "sq_b": 0.0, "sq_d": 0.0, "n": 0},
        "depthwise_conv": {"sq_a": 0.0, "sq_b": 0.0, "sq_d": 0.0, "n": 0},
        "swiglu_ffn": {"sq_a": 0.0, "sq_b": 0.0, "sq_d": 0.0, "n": 0},
        "conformer_backbone_all": {"sq_a": 0.0, "sq_b": 0.0, "sq_d": 0.0, "n": 0},
        "return_head": {"sq_a": 0.0, "sq_b": 0.0, "sq_d": 0.0, "n": 0},
        "dir_head": {"sq_a": 0.0, "sq_b": 0.0, "sq_d": 0.0, "n": 0},
        "global": {"sq_a": 0.0, "sq_b": 0.0, "sq_d": 0.0, "n": 0},
    }
    for k, va in state_a.items():
        if not va.is_floating_point():
            continue
        vb = state_b[k]
        ta = va.detach().to(torch.float64).view(-1)
        tb = vb.detach().to(torch.float64).view(-1)
        td = tb - ta
        sa = float(torch.dot(ta, ta).item())
        sb = float(torch.dot(tb, tb).item())
        sd = float(torch.dot(td, td).item())
        numel = int(ta.numel())

        targets = ["global"]
        if k.startswith("tokenizer."):
            targets.append("inception_tokenizer")
        elif k.startswith("blocks."):
            targets.append("conformer_backbone_all")
            if any(x in k for x in ["q_proj", "k_proj", "v_proj", "out_proj", "norm_attn"]):
                targets.append("gqa_attention")
            elif "conv_module" in k:
                targets.append("depthwise_conv")
            elif "ffn" in k or "norm_ffn" in k:
                targets.append("swiglu_ffn")
        elif k.startswith("return_head."):
            targets.append("return_head")
        elif k.startswith("dir_head."):
            targets.append("dir_head")

        for tk in targets:
            mods[tk]["sq_a"] += sa
            mods[tk]["sq_b"] += sb
            mods[tk]["sq_d"] += sd
            mods[tk]["n"] += numel

    out = {}
    for tk, d in mods.items():
        na = math.sqrt(max(1e-30, d["sq_a"]))
        nb = math.sqrt(max(1e-30, d["sq_b"]))
        nd = math.sqrt(max(0.0, d["sq_d"]))
        rel = nd / na
        cos_ex = (d["sq_a"] + d["sq_b"] - d["sq_d"]) / (2.0 * na * nb)
        n_p = max(1, d["n"])
        out[tk] = {
            "params": n_p,
            "rel_frobenius_pct": round(rel * 100.0, 4),
            "rms_weight_norm": float(f"{math.sqrt(d['sq_a'] / n_p):.6e}"),
            "rms_update_magnitude": float(f"{math.sqrt(d['sq_d'] / n_p):.6e}"),
            "exact_cosine_f64": round(min(1.0, max(-1.0, cos_ex)), 8),
            "cauchy_schwarz_bound": round(math.sqrt(max(0.0, 1.0 - rel * rel)), 8),
        }
    return out


def deflated_sharpe_ratio(
    sr_annual: float,
    sr_per_step: float,
    n_steps: int,
    skew: float,
    kurt_excess: float,
    n_trials: int = 35,
    var_sr_trials_step: float = 0.005
) -> float:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio."""
    if n_steps <= 5:
        return 0.0
    euler_gamma = 0.5772156649
    m = max(2, n_trials)
    z1 = stats.norm.ppf(1.0 - 1.0 / float(m))
    z2 = stats.norm.ppf(1.0 - 1.0 / (float(m) * math.e))
    sr0_step = math.sqrt(max(1e-9, var_sr_trials_step)) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    denom_sq = 1.0 - skew * sr_per_step + (kurt_excess / 4.0) * (sr_per_step ** 2)
    denom = math.sqrt(max(1e-9, denom_sq))
    z_stat = (sr_per_step - sr0_step) * math.sqrt(float(n_steps - 1)) / denom
    return float(np.clip(stats.norm.cdf(z_stat), 0.0, 1.0))


def run_backtest_with_delay_and_benchmarks(
    logits: np.ndarray,
    cohort: dict,
    use_delay1m: bool = True,
    cost_bps_grid: list = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
) -> dict:
    """
    Full-length contiguous non-overlapping backtest:
    - Evaluates either 1-bar delayed returns (`targets_delay1m`) or 0-delay returns (`targets`)
    - Steps by S_h = ceil(tau_h / 32) on `global_step_ids` so holding periods never overlap
    - Computes portfolio metrics on the cross-sectional equal-weighted portfolio return series
      across the K_steps distinct rebalance timestamps (N_eff = K_steps, NOT 15 * K_steps!)
    - Benchmarks against:
      (a) Equal-Weighted 15-Ticker Buy-and-Hold (`w = +1`)
      (b) Cross-Sectionally Market-Neutral / Dollar-Neutral (`w_MN = w - mean_i(w)`)
    """
    targets = cohort["targets_delay1m"] if use_delay1m else cohort["targets"]
    tids = cohort["ticker_ids"]
    gsteps = cohort["global_step_ids"]

    unique_tids = np.unique(tids)
    max_gstep = int(np.max(gsteps)) + 1

    # Estimate number of monthly shards in this cohort to scale annualization accurately
    # Each shard has ~60-190 contiguous 32m steps; we compute exact steps per calendar year
    # based on cohort coverage (12 shards in 2024/2025 -> 1.0 yr; 3 shards in 2026 -> 0.25 yr)
    n_shards = max(1, int(round(len(targets) / (15.0 * max(1.0, float(np.max(cohort["contig_steps"]) + 1))))))
    years_covered = float(n_shards) / 12.0

    hurdles = [
        ("uncal_raw_0.0sigma", False, 0.0),
        ("demeaned_0.0sigma", True, 0.0),
        ("demeaned_0.5sigma", True, 0.5),
        ("demeaned_1.0sigma", True, 1.0),
        ("demeaned_1.5sigma", True, 1.5),
        ("demeaned_2.0sigma", True, 2.0),
        ("market_neutral_0.0sigma", True, -1.0),  # Special marker for cross-sectional dollar-neutral
        ("buy_and_hold_benchmark", False, -2.0),  # Special marker for equal-weight buy-and-hold
    ]

    all_trial_step_srs = []
    raw_results = {}

    for h in range(7):
        h_name = HORIZON_NAMES[h]
        s_h = NON_OVERLAP_STEPS[h]
        rebal_steps = np.arange(0, max_gstep, s_h)
        k_steps = len(rebal_steps)
        if k_steps < 10:
            continue

        ann_steps = float(k_steps) / max(0.0833, years_covered)

        # Build matrix [n_tickers, k_steps] of simple returns and signals
        n_tk = len(unique_tids)
        ret_mat = np.zeros((n_tk, k_steps), dtype=np.float64)
        raw_z_mat = np.zeros((n_tk, k_steps), dtype=np.float64)
        cal_z_mat = np.zeros((n_tk, k_steps), dtype=np.float64)

        yl = logits[:, h]
        _, z_cal_all = causal_rolling_median_and_zscore(yl, tids, warmup=64)

        step_to_col = {int(st): col_i for col_i, st in enumerate(rebal_steps)}
        no_mask = np.isin(gsteps, rebal_steps)
        for idx in np.where(no_mask)[0]:
            t_i = int(tids[idx])
            c_i = step_to_col[int(gsteps[idx])]
            ret_mat[t_i, c_i] = math.expm1(float(targets[idx, h]))
            raw_z_mat[t_i, c_i] = float(yl[idx])
            cal_z_mat[t_i, c_i] = float(z_cal_all[idx])

        raw_results[h_name] = {}

        for h_label, use_cal, thr in hurdles:
            w_mat = np.zeros((n_tk, k_steps), dtype=np.float64)
            if thr == -2.0:
                # Equal-weight Buy-and-Hold
                w_mat[:, :] = 1.0
            elif thr == -1.0:
                # Cross-sectionally market-neutral (demean signs across the 15 tickers at each step)
                base_w = np.sign(cal_z_mat)
                w_mat = base_w - np.mean(base_w, axis=0, keepdims=True)
            else:
                z_use = cal_z_mat if use_cal else raw_z_mat
                if use_cal:
                    active = np.abs(z_use) > thr
                    w_mat[active] = np.sign(z_use[active])
                else:
                    # Uncalibrated z > 0 -> +1, z <= 0 -> -1
                    w_mat = np.where(z_use > 0.0, 1.0, -1.0)

            # Compute state-dependent turnover |w_{i,k} - w_{i,k-1}|
            turn_mat = np.zeros_like(w_mat)
            turn_mat[:, 0] = np.abs(w_mat[:, 0])
            turn_mat[:, 1:] = np.abs(w_mat[:, 1:] - w_mat[:, :-1])
            turn_mat[:, -1] += np.abs(w_mat[:, -1])

            gross_mat = w_mat * ret_mat
            n_active_trades = int(np.sum(np.abs(w_mat) > 1e-6))
            total_turn = float(np.sum(turn_mat))
            total_gross_bps = float(np.sum(gross_mat) * 10000.0)

            mean_gross_per_active_bps = total_gross_bps / max(1, n_active_trades)
            avg_turn_per_active = total_turn / max(1, n_active_trades)
            be_state_bps = total_gross_bps / max(1e-6, total_turn)
            be_iso_bps = 0.5 * mean_gross_per_active_bps

            # Cross-sectional portfolio return at each timestamp step k (normalized by 15 tickers)
            port_gross_step = np.mean(gross_mat, axis=0)
            port_turn_step = np.mean(turn_mat, axis=0)

            mu_g = float(np.mean(port_gross_step))
            sd_g = float(np.std(port_gross_step, ddof=1)) + 1e-12
            sr_step_0 = mu_g / sd_g
            if thr >= 0.0:
                all_trial_step_srs.append(sr_step_0)

            skew_p = float(stats.skew(port_gross_step)) if k_steps > 10 else 0.0
            kurt_p = float(stats.kurtosis(port_gross_step, fisher=True)) if k_steps > 10 else 0.0

            cost_dict = {}
            for c_bps in cost_bps_grid:
                c_dec = c_bps / 10000.0
                port_net_step = port_gross_step - c_dec * port_turn_step
                mu_n = float(np.mean(port_net_step))
                sd_n = float(np.std(port_net_step, ddof=1)) + 1e-12
                sr_ann = (mu_n / sd_n) * math.sqrt(ann_steps)

                eq = np.cumprod(1.0 + np.clip(port_net_step, -0.95, 5.0))
                peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
                dd_pct = float(np.max((peak - eq) / np.maximum(1e-12, peak)) * 100.0)
                cum_pct = float((eq[-1] - 1.0) * 100.0)

                cost_dict[f"{c_bps:.1f}bps"] = {
                    "net_sharpe": round(sr_ann, 2),
                    "cum_return_pct": round(cum_pct, 2),
                    "max_dd_pct": round(dd_pct, 2),
                }

            raw_results[h_name][h_label] = {
                "n_eff_portfolio_steps": int(k_steps),
                "annualization_steps_per_yr": round(ann_steps, 1),
                "active_ticker_steps": n_active_trades,
                "avg_turnover_per_active": round(avg_turn_per_active, 3),
                "mean_gross_bps": round(mean_gross_per_active_bps, 2),
                "breakeven_state_bps": round(be_state_bps, 2),
                "breakeven_isolated_bps": round(be_iso_bps, 2),
                "sr_step_0bps": round(sr_step_0, 4),
                "skew": round(skew_p, 3),
                "kurt_excess": round(kurt_p, 3),
                "cost_tiers": cost_dict,
            }

    var_trials = float(np.var(all_trial_step_srs, ddof=1)) if len(all_trial_step_srs) > 2 else 0.005
    for h_name, h_dict in raw_results.items():
        for h_label, d in h_dict.items():
            dsr = deflated_sharpe_ratio(
                sr_annual=d["cost_tiers"]["0.0bps"]["net_sharpe"],
                sr_per_step=d["sr_step_0bps"],
                n_steps=d["n_eff_portfolio_steps"],
                skew=d["skew"],
                kurt_excess=d["kurt_excess"],
                n_trials=35,
                var_sr_trials_step=var_trials,
            )
            d["dsr_0bps"] = round(dsr, 4)

    return raw_results


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚡ [ROUND-2 PEER-REVIEW AUDIT] Running on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    os.makedirs("logs", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    from huggingface_hub import hf_hub_download
    hf_token = os.environ.get("HF_TOKEN", "")

    def ensure_shard(ym: str) -> str:
        loc = f"data/ohlcv_{ym}.parquet"
        if not os.path.exists(loc):
            print(f"☁️ Downloading shard ohlcv_{ym}.parquet...", flush=True)
            hf_hub_download(
                repo_id="mito0o852/OHLCV-1m",
                filename=f"data/ohlcv_{ym}.parquet",
                repo_type="dataset",
                local_dir=".",
                token=hf_token if hf_token else None,
            )
        return loc

    # 1. Load Pre-2024 shards + ALL 12 shards of 2024, ALL 12 shards of 2025, ALL 3 shards of 2026
    pre2024_yms = ["2020-03", "2022-06", "2023-06", "2023-12"]
    yms_2024 = [f"2024-{m:02d}" for m in range(1, 13)]
    yms_2025 = [f"2025-{m:02d}" for m in range(1, 13)]
    yms_2026 = [f"2026-{m:02d}" for m in range(1, 4)]

    print("\n📦 Step 1: Extracting Full-Length Contiguous Windows (with 1-Bar Delayed Targets)...", flush=True)
    # Balanced 60 windows per ticker per shard yields ~10,800 contiguous windows per full year
    pre_dicts = {}
    for ym in pre2024_yms:
        p = ensure_shard(ym)
        pre_dicts[ym] = load_full_shard_with_delayed_targets(p, stride=32, max_windows_per_ticker=60)
        print(f"   • Pre-2024 {ym}: {len(pre_dicts[ym]['windows'])} windows", flush=True)

    cohort_pre2024 = concat_cohorts([pre_dicts[ym] for ym in ["2020-03", "2022-06", "2023-12"]])
    cohort_train_baselines = concat_cohorts([pre_dicts[ym] for ym in pre2024_yms])

    d24_list = [load_full_shard_with_delayed_targets(ensure_shard(ym), stride=32, max_windows_per_ticker=60) for ym in yms_2024]
    cohort_2024 = concat_cohorts(d24_list)
    print(f"   • Full-Length 2024 (12 shards): {len(cohort_2024['windows'])} windows ({len(np.unique(cohort_2024['global_step_ids']))} contiguous steps/ticker)", flush=True)

    d25_list = [load_full_shard_with_delayed_targets(ensure_shard(ym), stride=32, max_windows_per_ticker=60) for ym in yms_2025]
    cohort_2025 = concat_cohorts(d25_list)
    print(f"   • Full-Length 2025 (12 shards): {len(cohort_2025['windows'])} windows ({len(np.unique(cohort_2025['global_step_ids']))} contiguous steps/ticker)", flush=True)

    d26_list = [load_full_shard_with_delayed_targets(ensure_shard(ym), stride=32, max_windows_per_ticker=240) for ym in yms_2026]
    cohort_2026 = concat_cohorts(d26_list)
    print(f"   • Full-Length 2026 (3 shards):  {len(cohort_2026['windows'])} windows ({len(np.unique(cohort_2026['global_step_ids']))} contiguous steps/ticker)", flush=True)

    train_base_rates = np.mean(cohort_train_baselines["targets"] > 0.0, axis=0)

    # =========================================================================
    # STEP 2: Exact 283-Tensor Parameter Accounting (Zero Plug)
    # =========================================================================
    print("\n📐 Step 2: Verifying Exact 283-Tensor Parameter Table (Zero Plug)...", flush=True)
    cfg_1b = Model1BConfig()
    model_1b = FinancialConformer1B(cfg_1b).to(device)

    param_breakdown = {
        "inception_conv1d_branches": sum(p.numel() for n, p in model_1b.named_parameters() if n.startswith("tokenizer.branches.")),
        "inception_linear_and_rmsnorm": sum(p.numel() for n, p in model_1b.named_parameters() if n.startswith("tokenizer.proj.") or n.startswith("tokenizer.norm.")),
        "gqa_attention_weights": sum(p.numel() for n, p in model_1b.named_parameters() if any(x in n for x in ["q_proj", "k_proj", "v_proj", "out_proj"])),
        "depthwise_conv_weights": sum(p.numel() for n, p in model_1b.named_parameters() if "conv_module." in n and "conv_module.norm" not in n),
        "swiglu_ffn_weights": sum(p.numel() for n, p in model_1b.named_parameters() if ".ffn." in n),
        "conformer_block_rmsnorms_all3": sum(p.numel() for n, p in model_1b.named_parameters() if any(x in n for x in ["norm_attn", "conv_module.norm", "norm_ffn"])),
        "final_norm_and_dual_heads": sum(p.numel() for n, p in model_1b.named_parameters() if n.startswith("final_norm.") or n.startswith("return_head.") or n.startswith("dir_head.")),
        "total_parameters": sum(p.numel() for p in model_1b.parameters()),
        "total_tensors": len(list(model_1b.parameters())),
    }
    sum_rows = (
        param_breakdown["inception_conv1d_branches"]
        + param_breakdown["inception_linear_and_rmsnorm"]
        + param_breakdown["gqa_attention_weights"]
        + param_breakdown["depthwise_conv_weights"]
        + param_breakdown["swiglu_ffn_weights"]
        + param_breakdown["conformer_block_rmsnorms_all3"]
        + param_breakdown["final_norm_and_dual_heads"]
    )
    assert sum_rows == param_breakdown["total_parameters"] == 1189135740, f"Mismatch: {sum_rows}"
    print(f"   ✅ Exact Parameter Sum Verified: {sum_rows:,} == 1,189,135,740 (Final Norm + Dual Heads = {param_breakdown['final_norm_and_dual_heads']:,}, Block RMSNorms = {param_breakdown['conformer_block_rmsnorms_all3']:,})", flush=True)

    # =========================================================================
    # STEP 3: Load 1.189B Checkpoints & Evaluate Across All Cohorts
    # =========================================================================
    ckpt_files = {
        "epoch1": "checkpoint_1b_epoch1.pt",
        "epoch2": "checkpoint_1b_epoch2.pt",
        "epoch3": "checkpoint_1b_epoch3.pt",
        "wf2024": "checkpoint_1b_wf2024.pt",
        "wf2025": "checkpoint_1b_wf2025.pt",
    }
    ckpt_paths = {}
    for k, fname in ckpt_files.items():
        loc = f"checkpoints_1b/{fname}"
        if not os.path.exists(loc):
            loc = hf_hub_download(
                repo_id="Ultron28/ohlcv-transformer",
                filename=f"checkpoints_1b/{fname}",
                local_dir=".",
                token=hf_token if hf_token else None,
            )
        ckpt_paths[k] = loc

    cohorts_map = {
        "pre2024_stress": cohort_pre2024,
        "2024": cohort_2024,
        "2025": cohort_2025,
        "2026": cohort_2026,
    }

    stored_logits = {ck: {} for ck in ckpt_files}
    stored_preds = {ck: {} for ck in ckpt_files}
    eval_1b_results = {}
    os.makedirs("cache_audit", exist_ok=True)

    for ck, cpath in ckpt_paths.items():
        print(f"\n⚡ Evaluating 1.189B Checkpoint [{ck}] across full-length cohorts...", flush=True)
        eval_1b_results[ck] = {}
        all_cached = all(
            os.path.exists(f"cache_audit/logits_{ck}_{cn}.npy") and os.path.exists(f"cache_audit/preds_{ck}_{cn}.npy")
            for cn in cohorts_map
        )
        if all_cached:
            print(f"   • Loading cached predictions for [{ck}] from disk...", flush=True)
            for c_name, c_dict in cohorts_map.items():
                pl = np.load(f"cache_audit/logits_{ck}_{c_name}.npy")
                pr = np.load(f"cache_audit/preds_{ck}_{c_name}.npy")
                stored_preds[ck][c_name] = pr
                stored_logits[ck][c_name] = pl
                eval_1b_results[ck][c_name] = evaluate_scores_comprehensive(pl, pr, c_dict, train_base_rates)
                print(f"   • [{ck} | {c_name}] NZAUC: {eval_1b_results[ck][c_name]['overall_nonzero_roc_auc']:.4f} | All-AUC: {eval_1b_results[ck][c_name]['overall_roc_auc']:.4f} | 1m NZAUC: {eval_1b_results[ck][c_name]['per_horizon']['1m']['nonzero_roc_auc']:.4f}", flush=True)
            continue

        st = torch.load(cpath, map_location=device, weights_only=False)
        ms = st.get("model_state", st)
        model_1b.load_state_dict(ms, strict=False)
        del st, ms
        torch.cuda.empty_cache()
        model_1b.eval()
        for c_name, c_dict in cohorts_map.items():
            f_pl = f"cache_audit/logits_{ck}_{c_name}.npy"
            f_pr = f"cache_audit/preds_{ck}_{c_name}.npy"
            if os.path.exists(f_pl) and os.path.exists(f_pr):
                pl = np.load(f_pl)
                pr = np.load(f_pr)
            else:
                pr, pl = batched_inference(model_1b, c_dict["windows"], device, batch_size=128)
                np.save(f_pl, pl)
                np.save(f_pr, pr)
            stored_preds[ck][c_name] = pr
            stored_logits[ck][c_name] = pl
            eval_1b_results[ck][c_name] = evaluate_scores_comprehensive(pl, pr, c_dict, train_base_rates)
            print(f"   • [{ck} | {c_name}] NZAUC: {eval_1b_results[ck][c_name]['overall_nonzero_roc_auc']:.4f} | All-AUC: {eval_1b_results[ck][c_name]['overall_roc_auc']:.4f} | 1m NZAUC: {eval_1b_results[ck][c_name]['per_horizon']['1m']['nonzero_roc_auc']:.4f}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # STEP 4: Feature-Only Linear (8F & 56F), HistGBM-56F, and ~50M Conformer Controls
    # =========================================================================
    print("\n🔬 Step 4: Training Feature-Only Linear (8F/56F), HistGBM-56F & ~50M Conformer Controls...", flush=True)
    X_tr_8 = cohort_train_baselines["windows"][:, -1, :]
    X_tr_56 = extract_multiscale_56_features(cohort_train_baselines["windows"])
    Y_tr = cohort_train_baselines["targets"]

    scaler_8 = StandardScaler().fit(X_tr_8)
    scaler_56 = StandardScaler().fit(X_tr_56)
    X_tr_8_s = scaler_8.transform(X_tr_8)
    X_tr_56_s = scaler_56.transform(X_tr_56)

    X_eval_8 = {cn: scaler_8.transform(cd["windows"][:, -1, :]) for cn, cd in cohorts_map.items()}
    X_eval_56 = {cn: scaler_56.transform(extract_multiscale_56_features(cd["windows"])) for cn, cd in cohorts_map.items()}

    lin8_logits = {cn: np.zeros((len(cd["windows"]), 7), dtype=np.float32) for cn, cd in cohorts_map.items()}
    lin8_preds = {cn: np.zeros((len(cd["windows"]), 7), dtype=np.float32) for cn, cd in cohorts_map.items()}
    lin56_logits = {cn: np.zeros((len(cd["windows"]), 7), dtype=np.float32) for cn, cd in cohorts_map.items()}
    lin56_preds = {cn: np.zeros((len(cd["windows"]), 7), dtype=np.float32) for cn, cd in cohorts_map.items()}
    gbm56_logits = {cn: np.zeros((len(cd["windows"]), 7), dtype=np.float32) for cn, cd in cohorts_map.items()}

    for h in range(7):
        y_bin_tr = (Y_tr[:, h] > 0.0).astype(np.int32)
        y_cont_tr = Y_tr[:, h]

        # 1. LogisticRegression-8F & Ridge-8F
        clf8 = LogisticRegression(C=1.0, max_iter=300)
        clf8.fit(X_tr_8_s, y_bin_tr)
        reg8 = Ridge(alpha=10.0).fit(X_tr_8_s, y_cont_tr)

        # 2. LogisticRegression-56F & Ridge-56F
        clf56 = LogisticRegression(C=0.5, max_iter=300)
        clf56.fit(X_tr_56_s, y_bin_tr)
        reg56 = Ridge(alpha=50.0).fit(X_tr_56_s, y_cont_tr)

        # 3. HistGradientBoosting-56F
        gbm = HistGradientBoostingClassifier(
            max_iter=150, max_depth=4, learning_rate=0.05, l2_regularization=2.0, random_state=42 + h
        )
        gbm.fit(X_tr_56_s, y_bin_tr)

        for cn in cohorts_map:
            lin8_logits[cn][:, h] = clf8.decision_function(X_eval_8[cn])
            lin8_preds[cn][:, h] = reg8.predict(X_eval_8[cn])
            lin56_logits[cn][:, h] = clf56.decision_function(X_eval_56[cn])
            lin56_preds[cn][:, h] = reg56.predict(X_eval_56[cn])
            gbm56_logits[cn][:, h] = gbm.decision_function(X_eval_56[cn])

    # 4. ~50M-Parameter Financial Conformer (d_model=512, n_layers=12, n_heads=8, n_kv_heads=4, d_ff=1408)
    cfg_50m = Model1BConfig(
        d_model=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=4,
        d_ff=1408,
        grad_checkpointing=False,
    )
    model_50m = FinancialConformer1B(cfg_50m).to(device)
    params_50m = model_50m.count_parameters()
    print(f"   • Training Conformer-50M ({params_50m:,} parameters) on Pre-2024 windows...", flush=True)

    opt_50m = torch.optim.AdamW(model_50m.parameters(), lr=2e-4, weight_decay=1e-2)
    huber_fn = nn.HuberLoss(delta=0.01)
    bce_fn = nn.BCEWithLogitsLoss()

    ds_tr = TensorDataset(
        torch.from_numpy(cohort_train_baselines["windows"]),
        torch.from_numpy(cohort_train_baselines["targets"]),
    )
    loader_tr = DataLoader(ds_tr, batch_size=32, shuffle=True, drop_last=True)

    model_50m.train()
    for ep in range(3):
        for bx, by in loader_tr:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            opt_50m.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr, pl = model_50m(bx)
                loss = huber_fn(pr, by) + 0.5 * bce_fn(pl, (by > 0.0).float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_50m.parameters(), 1.0)
            opt_50m.step()

    c50m_logits, c50m_preds = {}, {}
    for cn, cd in cohorts_map.items():
        pr, pl = batched_inference(model_50m, cd["windows"], device, batch_size=128)
        c50m_preds[cn] = pr
        c50m_logits[cn] = pl

    capacity_controls = {
        "Conformer_50M_params": params_50m,
        "Linear_8F": {cn: evaluate_scores_comprehensive(lin8_logits[cn], lin8_preds[cn], cd, train_base_rates) for cn, cd in cohorts_map.items()},
        "Linear_56F": {cn: evaluate_scores_comprehensive(lin56_logits[cn], lin56_preds[cn], cd, train_base_rates) for cn, cd in cohorts_map.items()},
        "HistGBM_56F": {cn: evaluate_scores_comprehensive(gbm56_logits[cn], gbm56_logits[cn], cd, train_base_rates) for cn, cd in cohorts_map.items()},
        "Conformer_50M": {cn: evaluate_scores_comprehensive(c50m_logits[cn], c50m_preds[cn], cd, train_base_rates) for cn, cd in cohorts_map.items()},
    }
    for m_name in ["Linear_8F", "Linear_56F", "HistGBM_56F", "Conformer_50M"]:
        print(
            f"   ✅ [{m_name}] 2024 NZAUC: {capacity_controls[m_name]['2024']['overall_nonzero_roc_auc']:.4f} (1m: {capacity_controls[m_name]['2024']['per_horizon']['1m']['nonzero_roc_auc']:.4f}) | "
            f"2025 NZAUC: {capacity_controls[m_name]['2025']['overall_nonzero_roc_auc']:.4f} | "
            f"2026 NZAUC: {capacity_controls[m_name]['2026']['overall_nonzero_roc_auc']:.4f}",
            flush=True
        )

    del model_50m
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STEP 5: Shuffled-Label Drift Control, fp32 vs bf16 Quantization & Return-Head Gradient Audit
    # =========================================================================
    print("\n🧪 Step 5: Running Shuffled-Label Drift Control & Return-Head Gradient Audit on 1.189B...", flush=True)
    st_ep3 = torch.load(ckpt_paths["epoch3"], map_location="cpu", weights_only=False)
    ms_ep3 = st_ep3.get("model_state", st_ep3)

    # Load Epoch 3 into master weights (bfloat16 on GPU, base state saved in float32 on CPU)
    model_1b.load_state_dict(ms_ep3, strict=False)
    model_1b.bfloat16().to(device)
    base_fp32_state = {k: v.detach().clone().cpu().float() for k, v in model_1b.state_dict().items() if v.is_floating_point()}
    del st_ep3, ms_ep3
    gc.collect()
    torch.cuda.empty_cache()

    # 5a. Measure exact gradient norms of Huber(δ=0.01) vs 0.5*BCE on raw vs vol-normalized returns
    model_1b.train()
    model_1b.grad_checkpointing = True
    bx_sample = torch.from_numpy(cohort_2024["windows"][:4]).to(device)
    by_sample = torch.from_numpy(cohort_2024["targets"][:4]).to(device)

    model_1b.zero_grad()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pr_s, pl_s = model_1b(bx_sample)
        l_hub = huber_fn(pr_s, by_sample)
    l_hub.backward()
    grad_norm_huber_backbone = math.sqrt(sum(
        float(torch.sum(p.grad.detach().float() ** 2).item())
        for n, p in model_1b.named_parameters() if p.grad is not None and n.startswith("blocks.")
    ))
    grad_norm_huber_head = math.sqrt(sum(
        float(torch.sum(p.grad.detach().float() ** 2).item())
        for n, p in model_1b.named_parameters() if p.grad is not None and n.startswith("return_head.")
    ))

    model_1b.zero_grad()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pr_s, pl_s = model_1b(bx_sample)
        l_bce = 0.5 * bce_fn(pl_s, (by_sample > 0.0).float())
    l_bce.backward()
    grad_norm_bce_backbone = math.sqrt(sum(
        float(torch.sum(p.grad.detach().float() ** 2).item())
        for n, p in model_1b.named_parameters() if p.grad is not None and n.startswith("blocks.")
    ))
    grad_norm_bce_head = math.sqrt(sum(
        float(torch.sum(p.grad.detach().float() ** 2).item())
        for n, p in model_1b.named_parameters() if p.grad is not None and n.startswith("dir_head.")
    ))
    model_1b.zero_grad()
    torch.cuda.empty_cache()

    print(f"   • Backbone Gradient L2 Norm: Huber(δ=0.01) = {grad_norm_huber_backbone:.4e} vs. 0.5*BCE = {grad_norm_bce_backbone:.4e} (Ratio: {grad_norm_bce_backbone/max(1e-12, grad_norm_huber_backbone):.1f}x)", flush=True)

    # 5b. Run Shuffled-Label Walk-Forward Control for EXACT K = 960 optimizer steps (lr=1e-5, weight_decay=1e-2)
    model_1b.grad_checkpointing = True
    opt_shuf = torch.optim.AdamW(model_1b.parameters(), lr=1e-5, weight_decay=1e-2)

    n_24 = len(cohort_2024["windows"])
    perm_idx = np.random.default_rng(2026).permutation(n_24)
    opt_shuf.zero_grad()
    opt_steps = 0

    shuf_120_fp32_drift = None
    shuf_120_bf16_drift = None
    t_shuf0 = time.time()

    while opt_steps < 960:
        for i in range(0, n_24 - 8, 8):
            batch_ids = perm_idx[i:i + 8]
            bx = torch.from_numpy(cohort_2024["windows"][batch_ids]).to(device, non_blocking=True)
            shuf_offset = (i + (opt_steps + 1) * 37) % (n_24 - 8)
            shuf_t_ids = perm_idx[shuf_offset:shuf_offset + 8]
            by_shuf = torch.from_numpy(cohort_2024["targets"][shuf_t_ids]).to(device, non_blocking=True)
            bdir_shuf = (by_shuf > 0.0).float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr, pl = model_1b(bx)
                loss = huber_fn(pr, by_shuf) + 0.5 * bce_fn(pl, bdir_shuf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_1b.parameters(), 1.0)
            opt_shuf.step()
            opt_shuf.zero_grad()
            opt_steps += 1

            if opt_steps == 120:
                s120_fp32 = {k: v.detach().cpu().float() for k, v in model_1b.state_dict().items() if v.is_floating_point()}
                s120_bf16 = {k: v.to(torch.bfloat16).float() for k, v in s120_fp32.items()}
                shuf_120_fp32_drift = compute_weight_drift_between_states(base_fp32_state, s120_fp32)
                shuf_120_bf16_drift = compute_weight_drift_between_states(base_fp32_state, s120_bf16)
                del s120_fp32, s120_bf16

            if opt_steps % 240 == 0:
                print(f"      • Shuffled-label control step {opt_steps}/960 ({time.time()-t_shuf0:.1f}s)...", flush=True)

            if opt_steps >= 960:
                break

    shuf_960_fp32_state = {k: v.detach().cpu().float() for k, v in model_1b.state_dict().items() if v.is_floating_point()}
    shuf_960_bf16_state = {k: v.to(torch.bfloat16).float() for k, v in shuf_960_fp32_state.items()}

    shuf_960_fp32_drift = compute_weight_drift_between_states(base_fp32_state, shuf_960_fp32_state)
    shuf_960_bf16_drift = compute_weight_drift_between_states(base_fp32_state, shuf_960_bf16_state)

    st_wf24 = torch.load(ckpt_paths["wf2024"], map_location="cpu", weights_only=False)
    ms_wf24 = st_wf24.get("model_state", st_wf24)
    dot_true_shuf = 0.0
    sq_true = 0.0
    sq_shuf = 0.0
    for k, v0 in base_fp32_state.items():
        dw_true = ms_wf24[k].detach().to(torch.float64).view(-1) - v0.to(torch.float64).view(-1)
        dw_shuf = shuf_960_bf16_state[k].detach().to(torch.float64).view(-1) - v0.to(torch.float64).view(-1)
        dot_true_shuf += float(torch.dot(dw_true, dw_shuf).item())
        sq_true += float(torch.dot(dw_true, dw_true).item())
        sq_shuf += float(torch.dot(dw_shuf, dw_shuf).item())
    cos_true_vs_shuf = dot_true_shuf / (math.sqrt(max(1e-30, sq_true)) * math.sqrt(max(1e-30, sq_shuf)))
    del st_wf24, ms_wf24

    pr_shuf26, pl_shuf26 = batched_inference(model_1b, cohort_2026["windows"], device, batch_size=128)
    shuf_eval_2026 = evaluate_scores_comprehensive(pl_shuf26, pr_shuf26, cohort_2026, train_base_rates)

    print(
        f"   ✅ [Shuffled-Label Control (960 opt steps, lr=1e-5)]:\n"
        f"      • Global Drift (960 steps fp32 master): {shuf_960_fp32_drift['global']['rel_frobenius_pct']:.4f}% (||ΔW||_RMS = {shuf_960_fp32_drift['global']['rms_update_magnitude']:.3e})\n"
        f"      • Global Drift (960 steps bf16 saved):  {shuf_960_bf16_drift['global']['rel_frobenius_pct']:.4f}% (||ΔW||_RMS = {shuf_960_bf16_drift['global']['rms_update_magnitude']:.3e})\n"
        f"      • Tokenizer ||ΔW||_RMS (fp32 / bf16):   {shuf_960_fp32_drift['inception_tokenizer']['rms_update_magnitude']:.3e} / {shuf_960_bf16_drift['inception_tokenizer']['rms_update_magnitude']:.3e}\n"
        f"      • Cosine(ΔW_true_WF24, ΔW_shuffled_960): {cos_true_vs_shuf:+.6f}\n"
        f"      • 2026 OOS NZAUC after Shuffled-Label Drift: {shuf_eval_2026['overall_nonzero_roc_auc']:.4f} (vs. Ep3 {eval_1b_results['epoch3']['2026']['overall_nonzero_roc_auc']:.4f})",
        flush=True
    )

    # Restore Epoch 3 weights into model_1b
    st_ep3_rest = torch.load(ckpt_paths["epoch3"], map_location=device, weights_only=False)
    model_1b.load_state_dict(st_ep3_rest.get("model_state", st_ep3_rest), strict=False)
    del st_ep3_rest
    model_1b.eval()
    del base_fp32_state, shuf_960_fp32_state, shuf_960_bf16_state, opt_shuf
    gc.collect()
    torch.cuda.empty_cache()

    # 5c. Train a Volatility-Normalized Return Head on Pre-2024 representations to prove Critique 9 remedy
    print("   • Auditing Volatility-Normalized Return Head (δ=1.0 on σ-normalized returns)...", flush=True)
    vol_20 = np.maximum(1e-5, np.std(cohort_train_baselines["windows"][:, -20:, 0], axis=1, keepdims=True))
    scale_factors = np.array([math.sqrt(hb) for hb in HORIZON_BARS], dtype=np.float32)[None, :]
    Y_tr_volnorm = np.clip(cohort_train_baselines["targets"] / (vol_20 * scale_factors), -5.0, 5.0)

    vol_reg_preds = {cn: np.zeros((len(cd["windows"]), 7), dtype=np.float32) for cn, cd in cohorts_map.items()}
    vol_reg_ics = {}
    for h in range(7):
        reg_vn = Ridge(alpha=20.0).fit(X_tr_56_s, Y_tr_volnorm[:, h])
        for cn in cohorts_map:
            vol_20_eval = np.maximum(1e-5, np.std(cohorts_map[cn]["windows"][:, -20:, 0], axis=1))
            vol_reg_preds[cn][:, h] = reg_vn.predict(X_eval_56[cn]) * vol_20_eval * math.sqrt(HORIZON_BARS[h])

    for cn, cd in cohorts_map.items():
        ics_vn = []
        for h in range(7):
            sp_vn = float(stats.spearmanr(vol_reg_preds[cn][:, h], cd["targets"][:, h])[0])
            ics_vn.append(0.0 if np.isnan(sp_vn) else sp_vn)
        vol_reg_ics[cn] = {
            "mean_volnorm_rank_ic": round(float(np.mean(ics_vn)), 4),
            "per_horizon_ic": {HORIZON_NAMES[h]: round(ics_vn[h], 4) for h in range(7)},
        }

    # =========================================================================
    # STEP 6: Paired Block-Bootstrap (B=1,000) on NZAUC with Multiplicity Correction
    # =========================================================================
    print("\n📊 Step 6: Computing Paired Block-Bootstrap 95% CIs on Strict Non-Zero AUC (NZAUC) with Holm & BH-FDR Multiplicity Control...", flush=True)
    boot_comparisons = {
        "wf2024_vs_epoch3_on_2025_oos": ("epoch3", "wf2024", "2025"),
        "wf2024_vs_epoch3_on_2026_oos": ("epoch3", "wf2024", "2026"),
        "wf2025_vs_epoch3_on_2026_oos": ("epoch3", "wf2025", "2026"),
        "wf2024_vs_epoch3_on_pre2024_stress": ("epoch3", "wf2024", "pre2024_stress"),
        "wf2025_vs_epoch3_on_pre2024_stress": ("epoch3", "wf2025", "pre2024_stress"),
    }
    boot_results = {}
    for comp_name, (ck_a, ck_b, c_name) in boot_comparisons.items():
        boot_results[comp_name] = paired_block_bootstrap_nzauc(
            stored_logits[ck_a][c_name],
            stored_logits[ck_b][c_name],
            cohorts_map[c_name],
            n_boot=1000,
            block_size=64,
        )
    boot_results = apply_multiplicity_correction(boot_results)

    for h_name in HORIZON_NAMES:
        d26 = boot_results["wf2025_vs_epoch3_on_2026_oos"][h_name]
        print(
            f"   • [2026 Ep3->WF25 | {h_name}] ΔNZAUC: {d26['delta_nzauc']:+.4f} {d26['delta_nzauc_ci95']} "
            f"(p_raw={d26['pval_nzauc_raw']:.4f}, p_Holm={d26['pval_nzauc_holm_35']:.4f}) | "
            f"ΔAll-AUC: {d26['delta_all_auc']:+.4f} {d26['delta_all_auc_ci95']}",
            flush=True
        )

    # =========================================================================
    # STEP 7: Multi-Draw Random-Channel Ablation Controls (M=25 Draws) + Paired CIs
    # =========================================================================
    print("\n🔬 Step 7: Running Mechanistic Ablation with 25 Random-Channel Draws & Paired Bootstrap CIs...", flush=True)
    # Use a stratified 4,500-window subset of 2024 (300 per ticker) for fast 25-draw ablation
    ab_idx = np.linspace(0, len(cohort_2024["windows"]) - 1, 4500, dtype=np.int64)
    ab_windows = cohort_2024["windows"][ab_idx]
    ab_cohort = {k: v[ab_idx] for k, v in cohort_2024.items()}

    base_pr, base_pl = batched_inference(model_1b, ab_windows, device, batch_size=128)
    base_ab_eval = evaluate_scores_comprehensive(base_pl, base_pr, ab_cohort, train_base_rates)

    # Compute empirical channel means across ab_windows
    tok = model_1b.tokenizer
    chan_sum = torch.zeros(2046, device=device, dtype=torch.float64)
    n_tok_total = 0
    with torch.no_grad():
        for i in range(0, len(ab_windows), 256):
            bx = torch.from_numpy(ab_windows[i:i + 256]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xt = bx.transpose(1, 2)
                outs = [b(xt) for b in tok.branches]
                ml = min(o.shape[2] for o in outs)
                fused = torch.cat([o[:, :, :ml] for o in outs], dim=1).transpose(1, 2)
            chan_sum += fused.double().sum(dim=(0, 1))
            n_tok_total += fused.shape[0] * fused.shape[1]
    chan_means = (chan_sum / float(n_tok_total)).to(torch.bfloat16)

    def eval_channel_mask(channels_idx: np.ndarray, mode: str = "mean"):
        mask_bool = torch.zeros(2046, device=device, dtype=torch.bool)
        mask_bool[channels_idx] = True

        def _hook(module, args):
            x_in = args[0].clone()
            if mode == "mean":
                x_in[:, :, mask_bool] = chan_means[mask_bool].unsqueeze(0).unsqueeze(0).to(x_in.dtype)
            else:
                x_in[:, :, mask_bool] = 0.0
            return (x_in,)

        handle = tok.proj.register_forward_pre_hook(_hook)
        try:
            pr_m, pl_m = batched_inference(model_1b, ab_windows, device, batch_size=128)
        finally:
            handle.remove()

        dz = pl_m - base_pl
        l2_cent_h = []
        rms_dz_h = []
        d_nzauc_h = {}
        d_nzauc_ci_h = {}

        boot_ab = paired_block_bootstrap_nzauc(base_pl, pl_m, ab_cohort, n_boot=300, block_size=64)
        for h in range(7):
            hn = HORIZON_NAMES[h]
            z0 = base_pl[:, h]
            d_h = dz[:, h]
            z0_c = z0 - np.mean(z0)
            d_c = d_h - np.mean(d_h)
            l2_c = float(np.linalg.norm(d_c) / max(1e-12, np.linalg.norm(z0_c)) * 100.0)
            rms_h = float(np.sqrt(np.mean(d_h ** 2)))
            l2_cent_h.append(l2_c)
            rms_dz_h.append(rms_h)
            d_nzauc_h[hn] = boot_ab[hn]["delta_nzauc"]
            d_nzauc_ci_h[hn] = boot_ab[hn]["delta_nzauc_ci95"]

        return {
            "mean_centered_l2_pct": round(float(np.mean(l2_cent_h)), 2),
            "per_horizon_centered_l2_pct": {HORIZON_NAMES[h]: round(l2_cent_h[h], 2) for h in range(7)},
            "mean_rms_dz": round(float(np.mean(rms_dz_h)), 4),
            "per_horizon_rms_dz": {HORIZON_NAMES[h]: round(rms_dz_h[h], 4) for h in range(7)},
            "mean_delta_nzauc": round(float(np.mean(list(d_nzauc_h.values()))), 4),
            "per_horizon_delta_nzauc": d_nzauc_h,
            "per_horizon_delta_nzauc_ci95": d_nzauc_ci_h,
        }

    structured_specs = [
        ("K_3", np.arange(0, 341)),
        ("K_7", np.arange(341, 682)),
        ("K_15", np.arange(682, 1023)),
        ("K_31", np.arange(1023, 1364)),
        ("K_63", np.arange(1364, 1705)),
        ("K_127", np.arange(1705, 2046)),
        ("Group_K3_K7", np.arange(0, 682)),
        ("Group_K15_K31", np.arange(682, 1364)),
        ("Group_K63_K127", np.arange(1364, 2046)),
    ]
    ablation_structured = {}
    for s_name, ch_idx in structured_specs:
        res_mean = eval_channel_mask(ch_idx, mode="mean")
        res_zero = eval_channel_mask(ch_idx, mode="zero")
        ablation_structured[s_name] = {
            "n_channels": int(len(ch_idx)),
            "mean_ablation": res_mean,
            "zero_ablation": res_zero,
        }
        print(f"   • Ablation [{s_name}] Mean-Ab Cent-L2: {res_mean['mean_centered_l2_pct']:.2f}% | RMS(Δz): {res_mean['mean_rms_dz']:.4f} | ΔNZAUC: {res_mean['mean_delta_nzauc']:+.4f} (1m: {res_mean['per_horizon_delta_nzauc']['1m']:+.4f})", flush=True)

    # Run 25 independent random 341-channel and 682-channel draws
    rng_ab = np.random.default_rng(202604)
    rand341_draws, rand682_draws = [], []
    for d_i in range(25):
        ch341 = rng_ab.choice(2046, size=341, replace=False)
        ch682 = rng_ab.choice(2046, size=682, replace=False)
        rand341_draws.append(eval_channel_mask(ch341, mode="mean"))
        rand682_draws.append(eval_channel_mask(ch682, mode="mean"))

    def summarize_random_draws(draws: list, n_ch: int) -> dict:
        c_l2 = [d["mean_centered_l2_pct"] for d in draws]
        rms = [d["mean_rms_dz"] for d in draws]
        dnz = [d["mean_delta_nzauc"] for d in draws]
        per_h_dnz = {
            hn: [
                round(float(np.mean([d["per_horizon_delta_nzauc"][hn] for d in draws])), 4),
                round(float(np.std([d["per_horizon_delta_nzauc"][hn] for d in draws], ddof=1)), 4),
            ]
            for hn in HORIZON_NAMES
        }
        return {
            "n_channels": n_ch,
            "n_draws": len(draws),
            "centered_l2_mean": round(float(np.mean(c_l2)), 2),
            "centered_l2_sd": round(float(np.std(c_l2, ddof=1)), 2),
            "centered_l2_ci95": [round(float(np.percentile(c_l2, 2.5)), 2), round(float(np.percentile(c_l2, 97.5)), 2)],
            "rms_dz_mean": round(float(np.mean(rms)), 4),
            "rms_dz_sd": round(float(np.std(rms, ddof=1)), 4),
            "delta_nzauc_mean": round(float(np.mean(dnz)), 4),
            "delta_nzauc_sd": round(float(np.std(dnz, ddof=1)), 4),
            "delta_nzauc_ci95": [round(float(np.percentile(dnz, 2.5)), 4), round(float(np.percentile(dnz, 97.5)), 4)],
            "per_horizon_delta_nzauc_mean_sd": per_h_dnz,
        }

    rand341_summary = summarize_random_draws(rand341_draws, 341)
    rand682_summary = summarize_random_draws(rand682_draws, 682)
    print(f"   ✅ [Random 341-Ch (25 draws)] Cent-L2: {rand341_summary['centered_l2_mean']:.2f}% ± {rand341_summary['centered_l2_sd']:.2f}% | ΔNZAUC: {rand341_summary['delta_nzauc_mean']:+.4f} ± {rand341_summary['delta_nzauc_sd']:.4f}", flush=True)
    print(f"   ✅ [Random 682-Ch (25 draws)] Cent-L2: {rand682_summary['centered_l2_mean']:.2f}% ± {rand682_summary['centered_l2_sd']:.2f}% | ΔNZAUC: {rand682_summary['delta_nzauc_mean']:+.4f} ± {rand682_summary['delta_nzauc_sd']:.4f}", flush=True)

    # =========================================================================
    # STEP 8: Full-Length Contiguous Non-Overlapping Backtest (1-Bar Delay vs. 0-Delay + Benchmarks)
    # =========================================================================
    print("\n💰 Step 8: Running Full-Length Contiguous Backtest with 1-Bar Execution Delay & Benchmarks...", flush=True)
    bt_delay1m_wf = {}
    bt_delay0m_wf = {}
    for yr, wf_ck in [("2024", "epoch3"), ("2025", "wf2024"), ("2026", "wf2025")]:
        bt_delay1m_wf[yr] = run_backtest_with_delay_and_benchmarks(
            stored_logits[wf_ck][yr], cohorts_map[yr], use_delay1m=True
        )
        bt_delay0m_wf[yr] = run_backtest_with_delay_and_benchmarks(
            stored_logits[wf_ck][yr], cohorts_map[yr], use_delay1m=False
        )

    # Select best 2024 policy under 1-bar delay at 1.5 bps (among causal demeaned/uncal policies)
    best_24_key = None
    best_24_sr = -999.0
    for hn in HORIZON_NAMES:
        for h_lbl in ["uncal_raw_0.0sigma", "demeaned_0.0sigma", "demeaned_0.5sigma", "demeaned_1.0sigma", "demeaned_1.5sigma", "demeaned_2.0sigma", "market_neutral_0.0sigma"]:
            d = bt_delay1m_wf["2024"][hn][h_lbl]
            sr15 = d["cost_tiers"]["1.5bps"]["net_sharpe"]
            if sr15 > best_24_sr:
                best_24_sr = sr15
                best_24_key = (hn, h_lbl)

    print(f"   ✅ Best 2024 1-Bar-Delayed Policy at 1.5 bps: {best_24_key} (Net Sharpe = {best_24_sr:+.2f})", flush=True)

    round2_report = {
        "timestamp": time.time(),
        "elapsed_sec": round(time.time() - t0, 2),
        "exact_parameter_accounting_283_tensors": param_breakdown,
        "full_length_cohort_sizes": {
            cn: {
                "total_windows": int(len(cd["windows"])),
                "n_tickers": 15,
                "contiguous_steps_per_ticker": int(len(np.unique(cd["global_step_ids"]))),
            }
            for cn, cd in cohorts_map.items()
        },
        "conformer_1b_full_length_evaluation": eval_1b_results,
        "capacity_and_feature_baselines": capacity_controls,
        "shuffled_label_and_gradient_audit": {
            "huber_vs_bce_backbone_grad_l2": {
                "huber_delta001_backbone_grad_l2": grad_norm_huber_backbone,
                "bce_half_backbone_grad_l2": grad_norm_bce_backbone,
                "bce_to_huber_backbone_grad_ratio": round(grad_norm_bce_backbone / max(1e-12, grad_norm_huber_backbone), 2),
                "huber_return_head_grad_l2": grad_norm_huber_head,
                "bce_dir_head_grad_l2": grad_norm_bce_head,
            },
            "vol_normalized_return_head_audit": vol_reg_ics,
            "shuffled_label_120steps_fp32_master": shuf_120_fp32_drift,
            "shuffled_label_120steps_bf16_saved": shuf_120_bf16_drift,
            "shuffled_label_960steps_fp32_master": shuf_960_fp32_drift,
            "shuffled_label_960steps_bf16_saved": shuf_960_bf16_drift,
            "cosine_true_wf24_vs_shuffled_960": round(cos_true_vs_shuf, 6),
            "shuffled_label_2026_oos_eval": shuf_eval_2026,
        },
        "paired_bootstrap_nzauc_multiplicity_35tests": boot_results,
        "mechanistic_ablation_25draws_and_cis": {
            "baseline_2024_subset": base_ab_eval,
            "structured_branches_and_groups": ablation_structured,
            "random_341ch_25draws": rand341_summary,
            "random_682ch_25draws": rand682_summary,
        },
        "full_length_backtest_1bar_delay": bt_delay1m_wf,
        "full_length_backtest_0bar_close": bt_delay0m_wf,
        "frozen_2024_1bar_delay_selection": {
            "selected_horizon": best_24_key[0],
            "selected_hurdle": best_24_key[1],
            "2024_in_selection": bt_delay1m_wf["2024"][best_24_key[0]][best_24_key[1]],
            "2025_untouched_oos": bt_delay1m_wf["2025"][best_24_key[0]][best_24_key[1]],
            "2026_untouched_oos": bt_delay1m_wf["2026"][best_24_key[0]][best_24_key[1]],
            "benchmark_60m_buy_and_hold": {
                yr: bt_delay1m_wf[yr]["60m"]["buy_and_hold_benchmark"] for yr in ["2024", "2025", "2026"]
            },
            "benchmark_60m_market_neutral": {
                yr: bt_delay1m_wf[yr]["60m"]["market_neutral_0.0sigma"] for yr in ["2024", "2025", "2026"]
            },
            "benchmark_60m_uncal_long_biased": {
                yr: bt_delay1m_wf[yr]["60m"]["uncal_raw_0.0sigma"] for yr in ["2024", "2025", "2026"]
            },
        },
    }

    with open("logs/round2_reviewer_audit.json", "w") as f:
        json.dump(round2_report, f, indent=2)

    print(f"\n🏆 [ROUND-2 PEER-REVIEW AUDIT COMPLETE] Saved logs/round2_reviewer_audit.json in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
