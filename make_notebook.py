"""
Generates the turnkey Jupyter Notebook for Google Colab.
"""
import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# ⚡ ULTRON // Advanced OHLCV Convolutional Transformer\n",
                "### End-to-End Deep Learning on 90GB Minute Candlestick Data (`mito0o852/OHLCV-1m`)\n",
                "\n",
                "- **Architecture**: Reversible Instance Normalization (RevIN) + Multi-Scale Overlapping 1D Conv Tokenizer + RoPE + Conformer (FlashAttention-2 + Depthwise Separable Conv)\n",
                "- **Memory Protocol**: Month-by-month Parquet streaming with immediate cache eviction ($O(1)$ disk/RAM)\n",
                "- **GPU Acceleration**: Mixed Precision (FP16) + Gradient Accumulation + Automatic Google Drive Checkpointing"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Telemetry & GPU Verification\n",
                "!nvidia-smi"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Mount Google Drive for persistent checkpoints across sessions\n",
                "from google.colab import drive\n",
                "drive.mount('/content/drive', force_remount=False)\n",
                "!mkdir -p /content/drive/MyDrive/ohlcv_checkpoints"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Install High-Speed Parquet & Hugging Face Dependencies\n",
                "!pip install -q pyarrow fastparquet huggingface_hub pandas numpy torch"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Launch End-to-End Training Loop\n",
                "# Stream monthly shards from 2021 to 2025, keeping disk footprint < 1GB at all times\n",
                "!python3 train.py \\\n",
                "    --start_year 2021 \\\n",
                "    --end_year 2025 \\\n",
                "    --batch_size 64 \\\n",
                "    --grad_accum 4 \\\n",
                "    --lr 0.0003 \\\n",
                "    --epochs 5"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Inference / Model Evaluation Demo\n",
                "import torch\n",
                "from model import OHLCVTransformer\n",
                "from config import ModelConfig\n",
                "\n",
                "# Load best weights from Google Drive\n",
                "ckpt_path = '/content/drive/MyDrive/ohlcv_checkpoints/checkpoint_latest.pt'\n",
                "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                "\n",
                "cfg = ModelConfig()\n",
                "model = OHLCVTransformer(cfg).to(device)\n",
                "ckpt = torch.load(ckpt_path, map_location=device)\n",
                "model.load_state_dict(ckpt['model_state'])\n",
                "model.eval()\n",
                "print(f\"⚡ Loaded checkpoint from step {ckpt['global_step']} with Best Dir Acc: {ckpt.get('best_dir_acc', 0):.2f}%\")\n",
                "\n",
                "# Synthetic forward evaluation with shape [1, 512, 8]\n",
                "dummy_input = torch.randn(1, 512, 8, device=device)\n",
                "with torch.no_grad():\n",
                "    pred_returns, pred_logits = model(dummy_input)\n",
                "    pred_probs = torch.sigmoid(pred_logits)\n",
                "\n",
                "print(\"\\n--- Multi-Horizon Predictions ---\")\n",
                "horizons = [1, 3, 5, 10, 15]\n",
                "for h, r, p in zip(horizons, pred_returns[0].tolist(), pred_probs[0].tolist()):\n",
                "    print(f\"{h}m Horizon -> Expected Return: {r:+.4%}, Upward Probability: {p:.1%}\")"
            ]
        }
    ],
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "gpuType": "T4",
            "provenance": []
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

with open("/home/ultron/projects/ohlcv-transformer/OHLCV_Transformer_Colab.ipynb", "w") as f:
    json.dump(notebook, f, indent=2)
print("Turnkey notebook generated successfully.")
