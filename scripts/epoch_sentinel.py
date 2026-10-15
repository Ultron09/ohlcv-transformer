import os, sys, time, glob, subprocess, shutil
from huggingface_hub import HfApi

TOKEN = os.environ.get("HF_TOKEN")
if not TOKEN:
    token_path = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(token_path):
        TOKEN = open(token_path).read().strip()

REPO_ID = "Ultron28/ohlcv-transformer"
CKPT_DIR = "/content/ohlcv-transformer/checkpoints_1b"
LOG_FILE = "/content/train_1b.log"

print(f"⚡ [SENTINEL INIT] HF Token Present: {bool(TOKEN)} | Repo: {REPO_ID}")
api = HfApi(token=TOKEN)

def monitor_epochs():
    print("⚡ [EPOCH SENTINEL] Monitoring for Epoch 1 and Epoch 2 completions...")
    archived_epochs = set()

    # Check if epoch 1 already backed up
    if os.path.exists(os.path.join(CKPT_DIR, "checkpoint_1b_epoch1.pt")):
        archived_epochs.add(1)
    if os.path.exists(os.path.join(CKPT_DIR, "checkpoint_1b_epoch2.pt")):
        archived_epochs.add(2)

    while True:
        try:
            if os.path.exists(LOG_FILE):
                with open(LOG_FILE, "r") as f:
                    content = f.read()

                # Detect Epoch 1 completion
                if 1 not in archived_epochs:
                    # Condition: shard 168/168 finished OR Beginning Foundation Epoch 2 OR Step >= 4850 with shard 168
                    if "Shard 168/168 finished" in content or "Beginning Foundation Epoch 2" in content or "Completed Foundation Epoch 1" in content:
                        print("🎉 [EPOCH SENTINEL] Epoch 1 completion detected! Archiving checkpoint_1b_epoch1.pt...")
                        latest_path = os.path.join(CKPT_DIR, "checkpoint_1b_latest.pt")
                        if os.path.exists(latest_path):
                            epoch1_path = os.path.join(CKPT_DIR, "checkpoint_1b_epoch1.pt")
                            shutil.copyfile(latest_path, epoch1_path)
                            print(f"💾 [EPOCH SENTINEL] Created local epoch 1 backup: {epoch1_path} ({os.path.getsize(epoch1_path)/(1024**3):.2f} GB)")
                            if TOKEN:
                                print(f"☁️ [EPOCH SENTINEL] Uploading checkpoint_1b_epoch1.pt to Hugging Face ({REPO_ID})...")
                                api.upload_file(
                                    path_or_fileobj=epoch1_path,
                                    path_in_repo="checkpoints_1b/checkpoint_1b_epoch1.pt",
                                    repo_id=REPO_ID,
                                    repo_type="model"
                                )
                                print("✅ [EPOCH SENTINEL] Checkpoint for Epoch 1 securely archived to Hugging Face Model Hub!")
                            archived_epochs.add(1)

                # Detect Epoch 2 completion
                if 2 not in archived_epochs and 1 in archived_epochs:
                    if "Beginning Foundation Epoch 3" in content or "Completed Foundation Epoch 2" in content:
                        print("🎉 [EPOCH SENTINEL] Epoch 2 completion detected! Archiving checkpoint_1b_epoch2.pt...")
                        latest_path = os.path.join(CKPT_DIR, "checkpoint_1b_latest.pt")
                        if os.path.exists(latest_path):
                            epoch2_path = os.path.join(CKPT_DIR, "checkpoint_1b_epoch2.pt")
                            shutil.copyfile(latest_path, epoch2_path)
                            print(f"💾 [EPOCH SENTINEL] Created local epoch 2 backup: {epoch2_path}")
                            if TOKEN:
                                print(f"☁️ [EPOCH SENTINEL] Uploading checkpoint_1b_epoch2.pt to Hugging Face ({REPO_ID})...")
                                api.upload_file(
                                    path_or_fileobj=epoch2_path,
                                    path_in_repo="checkpoints_1b/checkpoint_1b_epoch2.pt",
                                    repo_id=REPO_ID,
                                    repo_type="model"
                                )
                                print("✅ [EPOCH SENTINEL] Checkpoint for Epoch 2 securely archived to Hugging Face Model Hub!")
                            archived_epochs.add(2)
        except Exception as e:
            print(f"⚠️ [EPOCH SENTINEL] Error during check: {e}")

        time.sleep(30)

if __name__ == "__main__":
    monitor_epochs()
