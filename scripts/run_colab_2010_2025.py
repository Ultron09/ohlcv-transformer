"""
⚡ ULTRON Systems // Autonomous 2010-2025 Multi-Year Training Orchestrator
Deploys and monitors the 16-year training run (192 monthly shards) on Google Colab GPU.
"""
import subprocess
import sys
import os
import time

SESSION_NAME = "ohlcv-2010-2025"

def run_cmd(cmd):
    print(f"⚡ Executing: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def main():
    print("="*75)
    print("⚡ ULTRON // 2010-2025 MULTI-YEAR TRAINING ORCHESTRATOR ONLINE")
    print("="*75)
    
    # 1. Package codebase
    print("⚡ Step 1: Packaging updated codebase...")
    tarball = "/home/ultron/projects/ohlcv-transformer/ohlcv_transformer.tar.gz"
    run_cmd(["tar", "-czf", tarball, "-C", "/home/ultron/projects/ohlcv-transformer",
             "config.py", "features.py", "dataset.py", "model.py", "loss.py", "train.py", "colab_runner.sh", "README.md"])
             
    # 2. Spin up Colab GPU session
    print(f"⚡ Step 2: Creating Colab T4 GPU session '{SESSION_NAME}'...")
    try:
        run_cmd(["colab", "new", "-s", SESSION_NAME, "--gpu", "T4"])
    except Exception as e:
        print(f"⚠️ Session may already exist or starting: {e}")

    # 3. Upload codebase
    print("⚡ Step 3: Uploading codebase to Colab...")
    run_cmd(["colab", "upload", tarball, "/content/ohlcv_transformer.tar.gz", "-s", SESSION_NAME])
    
    # 4. Prepare remote unpacker script
    setup_code = """
import subprocess, os, sys
os.makedirs("/content/ohlcv-transformer", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/ohlcv_transformer.tar.gz", "-C", "/content/ohlcv-transformer"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow", "fastparquet", "huggingface_hub"], check=True)
print("✅ Unpacked and ready.")
"""
    with open("/tmp/setup_remote_2010.py", "w") as f:
        f.write(setup_code)
    run_cmd(["colab", "exec", "-s", SESSION_NAME, "-f", "/tmp/setup_remote_2010.py"])

    # 5. Launch long-running 2010-2025 training in background on Colab
    print("⚡ Step 4: Launching 2010-2025 training loop...")
    launch_code = f"""
import subprocess, sys, os
os.environ["HF_TOKEN"] = "{os.environ.get('HF_TOKEN', '')}"
cmd = [
    sys.executable, "/content/ohlcv-transformer/train.py",
    "--start_year", "2010",
    "--end_year", "2025",
    "--batch_size", "64",
    "--grad_accum", "4",
    "--lr", "0.0003",
    "--epochs", "1"
]
with open("/content/train_2010_2025.log", "w") as f:
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd="/content/ohlcv-transformer")
print(f"🚀 Training launched with PID: {{p.pid}}")
"""
    with open("/tmp/launch_2010_2025.py", "w") as f:
        f.write(launch_code)
        
    run_cmd(["colab", "exec", "-s", SESSION_NAME, "-f", "/tmp/launch_2010_2025.py"])
    print(f"\n✅ [ULTRON] 2010-2025 Multi-Year Training successfully started on Colab GPU session '{SESSION_NAME}'.")
    print(f"   Log file located at /content/train_2010_2025.log on remote VM.")

if __name__ == '__main__':
    main()
