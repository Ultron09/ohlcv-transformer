"""
⚡ ULTRON Systems // Tier-1 Academic OOS Evaluation & Walk-Forward Suite
Engineered for NVIDIA A100 (80GB) Tensor Core GPUs (BF16 Precision)

Executes:
1. Static Zero-Shot Out-of-Sample Benchmark across 2024 (12 shards), 2025 (12 shards), 2026 (3 shards).
2. Continual Walk-Forward Online Adaptation (2024 adaptation -> test 2025 -> 2025 adaptation -> test 2026).
3. Friction-Adjusted Execution & Slippage Backtest (0, 2, 5, 10 bps).
4. Mechanistic Multi-Scale Inception Kernel Ablation (K=3, 7, 15, 31, 63, 127).
5. Automatic weight persistence (wf2024, wf2025) and telemetry upload to Hugging Face.
"""
import os
import sys
import gc
import json
import time
import math
import argparse
import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Any

from config import DatasetConfig
from config_1b import Model1BConfig, Training1BConfig
from dataset import StreamingShardManager, ShardedOHLCVDataset
from model_1b import FinancialConformer1B

HORIZON_NAMES = ["1m", "3m", "5m", "15m", "30m", "60m", "1d"]

def compute_metrics(all_preds: np.ndarray, all_logits: np.ndarray, all_targets: np.ndarray) -> Dict[str, Any]:
    """
    Computes financial machine learning metrics per forecast horizon:
    - Directional Accuracy (%)
    - Pearson Correlation (rho)
    - Spearman Rank Information Coefficient (Rank IC)
    - Huber Regression Loss
    - Directional BCE Loss
    """
    num_horizons = all_targets.shape[1]
    metrics = {
        "overall_dir_acc": 0.0,
        "per_horizon": {}
    }
    
    dir_accs = []
    
    for h in range(num_horizons):
        y_true = all_targets[:, h]
        y_pred = all_preds[:, h]
        y_logit = all_logits[:, h]
        
        # Filter valid numbers
        valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isnan(y_logit) | np.isinf(y_true) | np.isinf(y_pred))
        y_t = y_true[valid_mask]
        y_p = y_pred[valid_mask]
        y_l = y_logit[valid_mask]
        
        if len(y_t) < 10:
            continue
            
        # 1. Directional Accuracy
        correct_dir = ((y_l > 0.0) == (y_t > 0.0)).astype(np.float32)
        dir_acc = float(np.mean(correct_dir) * 100.0)
        dir_accs.append(dir_acc)
        
        # 2. Pearson Correlation
        pearson_r, _ = stats.pearsonr(y_p, y_t)
        if np.isnan(pearson_r):
            pearson_r = 0.0
            
        # 3. Spearman Rank IC
        spearman_rho, _ = stats.spearmanr(y_p, y_t)
        if np.isnan(spearman_rho):
            spearman_rho = 0.0
            
        # 4. Huber Loss
        err = np.abs(y_p - y_t)
        delta = 0.01
        huber = np.where(err <= delta, 0.5 * (err ** 2), delta * (err - 0.5 * delta))
        huber_val = float(np.mean(huber))
        
        h_name = HORIZON_NAMES[h] if h < len(HORIZON_NAMES) else f"h_{h}"
        metrics["per_horizon"][h_name] = {
            "dir_acc": round(dir_acc, 2),
            "pearson_r": round(float(pearson_r), 4),
            "spearman_rank_ic": round(float(spearman_rho), 4),
            "huber_loss": round(huber_val, 6)
        }
        
    metrics["overall_dir_acc"] = round(float(np.mean(dir_accs)) if dir_accs else 0.0, 2)
    return metrics

def run_backtest_simulation(all_preds: np.ndarray, all_targets: np.ndarray, horizon_idx: int = 3, slippage_bps_list: List[float] = [0.0, 2.0, 5.0, 10.0]) -> Dict[str, Any]:
    """
    Dollar-neutral Long/Short top-decile portfolio simulation.
    Goes Long top 10% predicted returns, Short bottom 10% predicted returns.
    Computes Sharpe, Sortino, Max Drawdown across transaction cost slippage grid.
    """
    y_true = all_targets[:, horizon_idx]
    y_pred = all_preds[:, horizon_idx]
    
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    
    n = len(y_pred)
    if n < 100:
        return {}
        
    k = max(10, n // 10) # top/bottom 10%
    sorted_indices = np.argsort(y_pred)
    short_idx = sorted_indices[:k]
    long_idx = sorted_indices[-k:]
    
    results = {}
    for bps in slippage_bps_list:
        cost = (bps / 10000.0) * 2.0 # Round-trip cost on entry and exit
        # Long returns minus short returns
        ret_long = y_true[long_idx] - cost
        ret_short = -y_true[short_idx] - cost
        
        strat_returns = np.concatenate([ret_long, ret_short])
        mean_ret = np.mean(strat_returns)
        std_ret = np.std(strat_returns) + 1e-8
        
        # Annualized Sharpe (assuming 15m intervals -> ~6500 periods/year)
        periods_per_year = 6500
        sharpe = (mean_ret / std_ret) * math.sqrt(periods_per_year)
        
        # Downside deviation for Sortino
        neg_returns = strat_returns[strat_returns < 0]
        downside_std = np.std(neg_returns) + 1e-8 if len(neg_returns) > 0 else 1e-8
        sortino = (mean_ret / downside_std) * math.sqrt(periods_per_year)
        
        # Max Drawdown
        cum_ret = np.cumsum(strat_returns)
        running_max = np.maximum.accumulate(cum_ret)
        drawdowns = running_max - cum_ret
        max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
        win_rate = float(np.mean(strat_returns > 0) * 100.0)
        
        results[f"{bps}bps"] = {
            "sharpe_ratio": round(float(sharpe), 2),
            "sortino_ratio": round(float(sortino), 2),
            "max_drawdown": round(float(max_dd), 4),
            "win_rate": round(float(win_rate), 2),
            "mean_return_bps": round(float(mean_ret * 10000), 2)
        }
    return results

class PaperEvaluationPipeline:
    def __init__(self, ckpt_path: str, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_cfg = Model1BConfig()
        self.train_cfg = Training1BConfig(device=device)
        self.ckpt_path = ckpt_path
        self.hf_token = os.environ.get("HF_TOKEN", "")
        self.hf_repo_id = os.environ.get("HF_REPO_ID", "Ultron28/ohlcv-transformer")
        
        print(f"⚡ [ULTRON OOS] Initializing Evaluation Engine on: {self.device}")
        if self.device.type == "cuda":
            print(f"⚡ [ULTRON OOS] GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            
        print(f"⚡ [ULTRON OOS] Instantiating 1.189B Parameter Architecture...")
        self.model = FinancialConformer1B(self.model_cfg).to(self.device)
        self.load_checkpoint(self.ckpt_path)

    def load_checkpoint(self, path: str):
        if not os.path.exists(path):
            print(f"⚠️ [ULTRON OOS] Checkpoint '{path}' not found locally. Attempting HF Hub fetch...")
            from huggingface_hub import hf_hub_download
            try:
                fname = os.path.basename(path)
                path = hf_hub_download(
                    repo_id=self.hf_repo_id,
                    filename=f"checkpoints_1b/{fname}",
                    token=self.hf_token,
                    local_dir="/content/ohlcv-transformer"
                )
                print(f"✅ [ULTRON OOS] Checkpoint downloaded from HF: {path}")
            except Exception as e:
                print(f"❌ [ULTRON OOS] Failed to download checkpoint: {e}")
                return
                
        print(f"⚡ [ULTRON OOS] Loading weights from {path} ...")
        state = torch.load(path, map_location=self.device, weights_only=False)
        model_state = state.get("model_state", state)
        # Handle bf16 conversion
        self.model.load_state_dict(model_state, strict=False)
        self.model.eval()
        step = state.get("global_step", "N/A")
        epoch = state.get("epoch", "N/A")
        print(f"✅ [ULTRON OOS] Foundation Weights Active | Origin Step: {step} | Epoch: {epoch}")

    def evaluate_dataset(self, shards_list: List[str], max_windows_per_shard: int = 4000, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Runs fast inference over shards list on A100."""
        self.model.eval()
        data_cfg = DatasetConfig(
            seq_len=self.train_cfg.seq_len,
            window_stride=self.train_cfg.window_stride,
            pred_horizons=self.train_cfg.pred_horizons,
            hf_token=self.hf_token
        )
        manager = StreamingShardManager(data_cfg)
        manager.parquet_files = [f for f in shards_list]
        
        all_p = []
        all_l = []
        all_t = []
        
        t0 = time.time()
        total_windows = 0
        
        with torch.no_grad():
            for s_idx, shard_dataset in enumerate(manager.stream_monthly_shards(start_shard_idx=0)):
                s_name = os.path.basename(manager.parquet_files[s_idx])
                loader = DataLoader(
                    shard_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=2,
                    pin_memory=True if self.device.type == "cuda" else False,
                    drop_last=False
                )
                
                shard_windows = 0
                for bx, by in loader:
                    bx = bx.to(self.device, non_blocking=True)
                    by = by.to(self.device, non_blocking=True)
                    
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        pred_ret, pred_logit = self.model(bx)
                        
                    all_p.append(pred_ret.float().cpu().numpy())
                    all_l.append(pred_logit.float().cpu().numpy())
                    all_t.append(by.float().cpu().numpy())
                    
                    shard_windows += len(bx)
                    total_windows += len(bx)
                    if shard_windows >= max_windows_per_shard:
                        break
                        
                elapsed = time.time() - t0
                win_s = total_windows / max(1e-4, elapsed)
                print(f"⚡ [OOS Eval] Processed {s_name} ({shard_windows} windows) | Cumulative: {total_windows} windows @ {win_s:.1f} win/s", flush=True)
                
        p_cat = np.concatenate(all_p, axis=0) if all_p else np.empty((0, 7))
        l_cat = np.concatenate(all_l, axis=0) if all_l else np.empty((0, 7))
        t_cat = np.concatenate(all_t, axis=0) if all_t else np.empty((0, 7))
        return p_cat, l_cat, t_cat

    def fine_tune_continual(self, shards_list: List[str], lr: float = 1e-5, max_steps_per_shard: int = 150, batch_size: int = 8, accum_steps: int = 8) -> str:
        """
        Continual online adaptation on temporal shards.
        Uses small learning rate to adapt weights without catastrophic forgetting.
        """
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        huber_loss = nn.HuberLoss(delta=0.01)
        bce_loss = nn.BCEWithLogitsLoss()
        
        data_cfg = DatasetConfig(
            seq_len=self.train_cfg.seq_len,
            window_stride=self.train_cfg.window_stride,
            pred_horizons=self.train_cfg.pred_horizons,
            hf_token=self.hf_token
        )
        manager = StreamingShardManager(data_cfg)
        manager.parquet_files = [f for f in shards_list]
        
        step = 0
        optimizer.zero_grad()
        t0 = time.time()
        print(f"\n🔄 [Continual Adaptation] Initiating online adaptation across {len(shards_list)} shards (LR: {lr})...")
        
        for s_idx, shard_dataset in enumerate(manager.stream_monthly_shards(start_shard_idx=0)):
            s_name = os.path.basename(manager.parquet_files[s_idx])
            loader = DataLoader(
                shard_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=2,
                pin_memory=True if self.device.type == "cuda" else False,
                drop_last=True
            )
            
            shard_steps = 0
            for bx, by in loader:
                bx = bx.to(self.device, non_blocking=True)
                by = by.to(self.device, non_blocking=True)
                
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    pred_ret, pred_logit = self.model(bx)
                    reg_l = huber_loss(pred_ret, by)
                    dir_l = bce_loss(pred_logit, (by > 0.0).float())
                    loss = (reg_l + 0.5 * dir_l) / accum_steps
                    
                loss.backward()
                shard_steps += 1
                
                if shard_steps % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    step += 1
                    
                if shard_steps >= max_steps_per_shard * accum_steps:
                    break
                    
            print(f"⚡ [Online Adaptation] Adapted on {s_name} | Total Optim Steps: {step} | Elapsed: {(time.time()-t0)/60:.1f}m", flush=True)
            
        self.model.eval()
        return f"adapted_{step}_steps"

    def save_checkpoint(self, filepath: str, meta: dict):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        bf16_state = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in self.model.state_dict().items()}
        torch.save({
            "model_state": bf16_state,
            "meta": meta,
            "saved_at": time.time()
        }, filepath)
        print(f"💾 [ULTRON OOS] Checkpoint saved: {filepath} ({os.path.getsize(filepath)/(1e9):.2f} GB)")
        
        # Background sync to HF
        if self.hf_token:
            fname = os.path.basename(filepath)
            def _uploader():
                try:
                    from huggingface_hub import HfApi
                    api = HfApi(token=self.hf_token)
                    api.upload_file(
                        path_or_fileobj=filepath,
                        path_in_repo=f"checkpoints_1b/{fname}",
                        repo_id=self.hf_repo_id,
                        repo_type="model"
                    )
                    print(f"☁️ [ULTRON OOS] Uploaded {fname} to Hugging Face Model Hub ({self.hf_repo_id})!", flush=True)
                except Exception as ex:
                    print(f"⚠️ [ULTRON OOS] HF upload notice: {ex}")
            import threading
            threading.Thread(target=_uploader, daemon=True).start()

    def run_kernel_ablation(self, test_shard: str) -> Dict[str, Any]:
        """
        Mechanistic Kernel Ablation:
        Zeros out individual Inception convolution kernel branches (K=3, 7, 15, 31, 63, 127)
        and evaluates directional accuracy drop across horizons.
        """
        print(f"\n🔬 [Ablation] Testing Mechanistic Inception Kernel Receptive Fields on {test_shard}...")
        self.model.eval()
        
        # Baseline
        p_base, l_base, t_base = self.evaluate_dataset([test_shard], max_windows_per_shard=1000)
        base_metrics = compute_metrics(p_base, l_base, t_base)
        
        kernels = [3, 7, 15, 31, 63, 127]
        ablation_results = {
            "baseline": base_metrics["per_horizon"],
            "ablated_branches": {}
        }
        
        tokenizer = self.model.tokenizer
        for idx, k in enumerate(kernels):
            branch = tokenizer.branches[idx]
            # Save original weights
            orig_weight = branch[0].weight.data.clone()
            
            # Zero out branch
            branch[0].weight.data.zero_()
            
            p_ab, l_ab, t_ab = self.evaluate_dataset([test_shard], max_windows_per_shard=1000)
            ab_metrics = compute_metrics(p_ab, l_ab, t_ab)
            
            # Restore weights
            branch[0].weight.data.copy_(orig_weight)
            
            ablation_results["ablated_branches"][f"K_{k}"] = {
                "overall_acc": ab_metrics["overall_dir_acc"],
                "delta_1m": round(ab_metrics["per_horizon"].get("1m", {}).get("dir_acc", 0.0) - base_metrics["per_horizon"].get("1m", {}).get("dir_acc", 0.0), 2),
                "delta_15m": round(ab_metrics["per_horizon"].get("15m", {}).get("dir_acc", 0.0) - base_metrics["per_horizon"].get("15m", {}).get("dir_acc", 0.0), 2),
                "delta_1d": round(ab_metrics["per_horizon"].get("1d", {}).get("dir_acc", 0.0) - base_metrics["per_horizon"].get("1d", {}).get("dir_acc", 0.0), 2)
            }
            print(f"  • Kernel K={k:3d} Masked | 1m Δ: {ablation_results['ablated_branches'][f'K_{k}']['delta_1m']}% | 15m Δ: {ablation_results['ablated_branches'][f'K_{k}']['delta_15m']}% | 1d Δ: {ablation_results['ablated_branches'][f'K_{k}']['delta_1d']}%")
            
        return ablation_results

def main():
    parser = argparse.ArgumentParser(description="ULTRON Tier-1 Paper OOS Evaluation Pipeline")
    parser.add_argument("--checkpoint", default="/content/ohlcv-transformer/checkpoints_1b/checkpoint_1b_epoch3.pt", help="Baseline checkpoint")
    parser.add_argument("--device", default="cuda", help="Execution accelerator")
    parser.add_argument("--out_json", default="/content/logs/oos_evaluation_results.json", help="Path to output JSON")
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    
    pipeline = PaperEvaluationPipeline(ckpt_path=args.checkpoint, device=args.device)
    
    # Discover 2024, 2025, 2026 shards
    shards_2024 = [f"data/ohlcv_2024-{m:02d}.parquet" for m in range(1, 13)]
    shards_2025 = [f"data/ohlcv_2025-{m:02d}.parquet" for m in range(1, 13)]
    shards_2026 = [f"data/ohlcv_2026-{m:02d}.parquet" for m in range(1, 4)]
    
    full_report = {
        "benchmark_timestamp": time.time(),
        "model": "1.189B Parameter Financial Conformer",
        "foundation_checkpoint": args.checkpoint,
        "static_oos_zero_shot": {},
        "continual_walk_forward": {},
        "friction_backtest": {},
        "kernel_ablation": {}
    }
    
    # =========================================================================
    # SUITE 1: Static Zero-Shot Out-of-Sample Benchmark
    # =========================================================================
    print("\n" + "="*75)
    print("⚡ [SUITE 1] STATIC ZERO-SHOT OOS BENCHMARK (2024, 2025, 2026)")
    print("="*75)
    
    for year_label, year_shards in [("2024", shards_2024), ("2025", shards_2025), ("2026", shards_2026)]:
        print(f"\n📊 Evaluating Year {year_label} ({len(year_shards)} shards)...")
        p, l, t = pipeline.evaluate_dataset(year_shards, max_windows_per_shard=3500)
        metrics = compute_metrics(p, l, t)
        backtest = run_backtest_simulation(p, t, horizon_idx=3) # 15m horizon
        
        full_report["static_oos_zero_shot"][year_label] = {
            "metrics": metrics,
            "backtest_15m": backtest,
            "samples_evaluated": len(p)
        }
        print(f"✅ [Year {year_label}] Overall Directional Acc: {metrics['overall_dir_acc']}% | 15m Acc: {metrics['per_horizon'].get('15m', {}).get('dir_acc')}% | 1h Acc: {metrics['per_horizon'].get('60m', {}).get('dir_acc')}%")
        if "2bps" in backtest:
            print(f"   ↳ 15m Dollar-Neutral Sharpe (2bps): {backtest['2bps']['sharpe_ratio']} | Sortino: {backtest['2bps']['sortino_ratio']} | WinRate: {backtest['2bps']['win_rate']}%")

    # Save intermediate results
    with open(args.out_json, "w") as f:
        json.dump(full_report, f, indent=2)

    # =========================================================================
    # SUITE 2: Continual Walk-Forward Online Adaptation
    # =========================================================================
    print("\n" + "="*75)
    print("⚡ [SUITE 2] CONTINUAL WALK-FORWARD ONLINE ADAPTATION")
    print("="*75)
    
    # 1. Adapt on 2024
    pipeline.fine_tune_continual(shards_2024, lr=1e-5, max_steps_per_shard=100)
    wf2024_path = "/content/ohlcv-transformer/checkpoints_1b/checkpoint_1b_wf2024.pt"
    pipeline.save_checkpoint(wf2024_path, meta={"adapted_on": "2024", "base": args.checkpoint})
    
    # 2. Test adapted model on 2025
    print("\n📊 Evaluating 2024-Adapted Model on 2025 Shards...")
    p_2025_wf, l_2025_wf, t_2025_wf = pipeline.evaluate_dataset(shards_2025, max_windows_per_shard=3500)
    metrics_2025_wf = compute_metrics(p_2025_wf, l_2025_wf, t_2025_wf)
    backtest_2025_wf = run_backtest_simulation(p_2025_wf, t_2025_wf, horizon_idx=3)
    full_report["continual_walk_forward"]["test_2025_with_wf2024"] = {
        "metrics": metrics_2025_wf,
        "backtest_15m": backtest_2025_wf
    }
    print(f"✅ [Walk-Forward 2025] Overall Dir Acc: {metrics_2025_wf['overall_dir_acc']}% (Zero-Shot was: {full_report['static_oos_zero_shot']['2025']['metrics']['overall_dir_acc']}%)")
    
    # 3. Adapt on 2025
    pipeline.fine_tune_continual(shards_2025, lr=1e-5, max_steps_per_shard=100)
    wf2025_path = "/content/ohlcv-transformer/checkpoints_1b/checkpoint_1b_wf2025.pt"
    pipeline.save_checkpoint(wf2025_path, meta={"adapted_on": "2024+2025", "base": wf2024_path})
    
    # 4. Test adapted model on 2026
    print("\n📊 Evaluating 2025-Adapted Model on 2026 Shards...")
    p_2026_wf, l_2026_wf, t_2026_wf = pipeline.evaluate_dataset(shards_2026, max_windows_per_shard=3500)
    metrics_2026_wf = compute_metrics(p_2026_wf, l_2026_wf, t_2026_wf)
    backtest_2026_wf = run_backtest_simulation(p_2026_wf, t_2026_wf, horizon_idx=3)
    full_report["continual_walk_forward"]["test_2026_with_wf2025"] = {
        "metrics": metrics_2026_wf,
        "backtest_15m": backtest_2026_wf
    }
    print(f"✅ [Walk-Forward 2026] Overall Dir Acc: {metrics_2026_wf['overall_dir_acc']}% (Zero-Shot was: {full_report['static_oos_zero_shot']['2026']['metrics']['overall_dir_acc']}%)")

    # =========================================================================
    # SUITE 3: Mechanistic Kernel Ablation
    # =========================================================================
    print("\n" + "="*75)
    print("⚡ [SUITE 3] MECHANISTIC INCEPTION KERNEL ABLATION")
    print("="*75)
    ablation_out = pipeline.run_kernel_ablation(shards_2024[0])
    full_report["kernel_ablation"] = ablation_out

    # Save final report
    with open(args.out_json, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"\n🏆 [ULTRON OOS] Complete Evaluation Matrix Serialized: {args.out_json}")
    
    # Push to HF
    if pipeline.hf_token:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=pipeline.hf_token)
            api.upload_file(
                path_or_fileobj=args.out_json,
                path_in_repo="logs/oos_evaluation_results.json",
                repo_id=pipeline.hf_repo_id,
                repo_type="model"
            )
            print("☁️ [ULTRON OOS] Final Academic Telemetry Uploaded to Hugging Face Model Hub!")
        except Exception as e:
            print(f"⚠️ HF upload notice: {e}")

if __name__ == "__main__":
    main()
