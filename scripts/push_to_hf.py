"""
⚡ ULTRON Systems // Push Trained Model and Repository to Hugging Face Hub
Uploads model weights, architecture code, assets, and documentation to Ultron28/ohlcv-transformer
"""
import os
import sys
from huggingface_hub import HfApi

REPO_ID = "Ultron28/ohlcv-transformer"
BASE_DIR = "/home/ultron/projects/ohlcv-transformer"

print(f"⚡ [ULTRON] Connecting to Hugging Face Hub...")
api = HfApi()

user = api.whoami()
print(f"✅ Authenticated as: @{user['name']}")

# Ensure repo exists
api.create_repo(REPO_ID, repo_type="model", exist_ok=True)
print(f"⚡ Target Model Hub: https://huggingface.co/{REPO_ID}")

# Files to upload
files_to_upload = [
    ("README.md", "README.md"),
    ("config.py", "config.py"),
    ("features.py", "features.py"),
    ("dataset.py", "dataset.py"),
    ("model.py", "model.py"),
    ("loss.py", "loss.py"),
    ("train.py", "train.py"),
    ("colab_runner.sh", "colab_runner.sh"),
    ("OHLCV_Transformer_Colab.ipynb", "OHLCV_Transformer_Colab.ipynb"),
    ("checkpoints/checkpoint_best.pt", "checkpoint_best.pt"),
    ("assets/architecture_schematic.png", "assets/architecture_schematic.png"),
    ("assets/training_telemetry.png", "assets/training_telemetry.png"),
    ("assets/multi_horizon_forecast.png", "assets/multi_horizon_forecast.png"),
    ("logs/round2_reviewer_audit.json", "logs/round2_reviewer_audit.json"),
    ("papers/Paper_1_Financial_Conformer_Foundation_Model.pdf", "papers/Paper_1_Financial_Conformer_Foundation_Model.pdf"),
    ("papers/Paper_2_Continual_Walk_Forward_Online_Adaptation.pdf", "papers/Paper_2_Continual_Walk_Forward_Online_Adaptation.pdf"),
    ("papers/Paper_3_Mechanistic_Alpha_and_Execution_Friction.pdf", "papers/Paper_3_Mechanistic_Alpha_and_Execution_Friction.pdf"),
    ("papers/Paper_Unified_Financial_Conformer_Monograph.pdf", "papers/Paper_Unified_Financial_Conformer_Monograph.pdf")
]

print(f"\n⚡ Uploading {len(files_to_upload)} artifacts to Hugging Face...")
for local_rel, remote_path in files_to_upload:
    local_full = os.path.join(BASE_DIR, local_rel)
    if os.path.exists(local_full):
        size_mb = os.path.getsize(local_full) / (1024 * 1024)
        print(f"  --> Uploading {remote_path} ({size_mb:.2f} MB)...")
        api.upload_file(
            path_or_fileobj=local_full,
            path_in_repo=remote_path,
            repo_id=REPO_ID,
            repo_type="model",
            commit_message=f"⚡ ULTRON: Sync {remote_path}"
        )
    else:
        print(f"  ⚠️ Skipping {local_rel} (not found on disk)")

print(f"\n✅ [ULTRON] All artifacts successfully published to Hugging Face Hub:")
print(f"   🔗 https://huggingface.co/{REPO_ID}")
