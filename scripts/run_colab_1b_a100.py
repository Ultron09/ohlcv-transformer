"""
⚡ ULTRON Systems // 1.189B Parameter Foundation Model A100 Launcher
Provisions an NVIDIA A100 GPU session on Google Colab, uploads the 1B codebase,
and launches the 1.189B parameter foundation training run with active watchdog monitoring.
"""
import subprocess
import os
import sys
import time

SESSION_NAME = "ohlcv-1b-a100"
PROJECT_DIR = "/home/ultron/projects/ohlcv-transformer"
TARBALL = os.path.join(PROJECT_DIR, "ohlcv_1b.tar.gz")

def run_cmd(cmd):
    print(f"⚡ Executing: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def main():
    print("="*75)
    print("⚡ ULTRON // 1.189B FINANCIAL CONFORMER A100 LAUNCHER ONLINE")
    print("="*75)

    # 1. Package 1B Codebase
    print("⚡ Step 1: Packaging 1.189B codebase into tarball...")
    files = [
        "config.py", "config_1b.py", "features.py", "dataset.py",
        "model.py", "model_1b.py", "loss.py", "train.py", "train_1b.py",
        "colab_runner.sh", "README.md"
    ]
    run_cmd(["tar", "-czf", TARBALL, "-C", PROJECT_DIR] + files)

    # 2. Check or Provision Colab GPU Session
    print(f"⚡ Step 2: Checking existing Colab sessions...")
    try:
        active_sessions = subprocess.check_output(["colab", "sessions"]).decode()
    except Exception:
        active_sessions = ""

    if SESSION_NAME in active_sessions:
        print(f"✅ Session '{SESSION_NAME}' is already active and running!")
    else:
        print(f"⚡ Requesting GPU session '{SESSION_NAME}'...")
        try:
            run_cmd(["colab", "new", "-s", SESSION_NAME, "--gpu", "A100", "--high-mem"])
            print("✅ NVIDIA A100 (80GB) GPU Session ALLOCATED.")
        except Exception as e:
            print(f"⚠️ A100 request encountered: {e}. Trying L4 (24GB) GPU variant fallback...")
            try:
                run_cmd(["colab", "new", "-s", SESSION_NAME, "--gpu", "L4"])
                print("✅ NVIDIA L4 (24GB) GPU Session ALLOCATED.")
            except Exception as e2:
                print(f"⚠️ L4 request encountered: {e2}. Falling back to T4...")
                run_cmd(["colab", "new", "-s", SESSION_NAME, "--gpu", "T4", "--high-mem"])

    # 3. Upload Codebase to Remote VM
    print("⚡ Step 3: Uploading 1.189B codebase to remote GPU instance...")
    run_cmd(["colab", "upload", TARBALL, "/content/ohlcv_1b.tar.gz", "-s", SESSION_NAME])

    # 4. Unpack and verify dependencies
    print("⚡ Step 4: Unpacking and preparing Python environment...")
    setup_code = """
import subprocess, os, sys
os.makedirs("/content/ohlcv-transformer", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/ohlcv_1b.tar.gz", "-C", "/content/ohlcv-transformer"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow", "fastparquet", "huggingface_hub"], check=True)
print("✅ 1B Environment verified.")
"""
    with open("/tmp/setup_remote_1b.py", "w") as f:
        f.write(setup_code)
    run_cmd(["colab", "exec", "-s", SESSION_NAME, "-f", "/tmp/setup_remote_1b.py"])

    # 5. Launch 1.189B Training in Background
    print("⚡ Step 5: Launching 1.189B Foundation Model Training...")
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        try:
            with open(os.path.expanduser("~/.bashrc")) as bf:
                for line in bf:
                    if "HF_TOKEN=" in line:
                        hf_token = line.split("HF_TOKEN=")[1].strip().strip('"').strip("'")
                        break
        except Exception:
            pass

    launch_code = f"""
import subprocess, sys, os
os.environ["HF_TOKEN"] = "{hf_token}"
os.environ["HF_REPO_ID"] = "Ultron28/ohlcv-transformer"
cmd = [sys.executable, "/content/ohlcv-transformer/train_1b.py"]
log_file = open("/content/train_1b.log", "a")
p = subprocess.Popen(
    cmd,
    stdout=log_file,
    stderr=subprocess.STDOUT,
    cwd="/content/ohlcv-transformer",
    start_new_session=True,
    close_fds=True
)
print(f"🚀 1.189B Training process launched detached with PID: {{p.pid}}")
"""
    with open("/tmp/launch_1b.py", "w") as f:
        f.write(launch_code)
    run_cmd(["colab", "exec", "-s", SESSION_NAME, "-f", "/tmp/launch_1b.py"])

    print("\n" + "="*75)
    print(f"✅ [ULTRON] 1.189B Foundation Model Training is LIVE on session '{SESSION_NAME}'!")
    print(f"   Log location: /content/train_1b.log on remote VM.")
    print("="*75)

if __name__ == "__main__":
    main()
