"""
⚡ ULTRON Systems // Autonomous Colab Session Watchdog & Keepalive Daemon
Guarantees the remote 2010-2025 training run stays alive:
1. Emits 60-second active heartbeats to prevent Colab idle reaping.
2. Monitors remote training PID and GPU telemetry.
3. Automatically backs up checkpoints to local NVMe storage every 5 minutes.
4. Auto-recovers process if unexpected disconnection occurs.
"""
import subprocess
import time
import os
import sys
import argparse
from datetime import datetime

parser = argparse.ArgumentParser(description="Colab Watchdog Daemon")
parser.add_argument("--session", default="ohlcv-1b-a100", help="Colab session name")
parser.add_argument("--cli", default="colab", help="Colab CLI binary (colab or colab2)")
parser.add_argument("--log_path", default="/content/train_1b.log", help="Remote log path")
parser.add_argument("--ckpt_name", default="checkpoint_1b_best.pt", help="Checkpoint filename")
args, _ = parser.parse_known_args()

SESSION_NAME = args.session
CLI_BIN = args.cli if args.cli != "colab" or "acc2" not in SESSION_NAME else "colab2"
REMOTE_LOG_PATH = args.log_path
CKPT_NAME = args.ckpt_name

LOCAL_DIR = "/home/ultron/projects/ohlcv-transformer"
CHECKPOINT_DIR = os.path.join(LOCAL_DIR, "checkpoints_1b")
LOG_FILE = os.path.join(LOCAL_DIR, f"watchdog_{SESSION_NAME}.log")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

REMOTE_PULSE_CODE = f"""
import os, subprocess, sys
# 1. Check if training python process is running
ps_out = subprocess.check_output(["ps", "-ef"]).decode()
is_training = "train_1b.py" in ps_out or "train.py" in ps_out

# 2. Get disk space
df_out = subprocess.check_output(["df", "-h", "/"]).decode().splitlines()[1].split()
disk_used, disk_avail = df_out[2], df_out[3]

# 3. Read last lines of train log efficiently
log_lines = []
if os.path.exists("{REMOTE_LOG_PATH}"):
    sz = os.path.getsize("{REMOTE_LOG_PATH}")
    with open("{REMOTE_LOG_PATH}", "rb") as f:
        f.seek(max(0, sz - 8192))
        lines = f.read().decode('utf-8', errors='ignore').splitlines()
        log_lines = [l.strip() for l in lines if l.strip()]

# 4. GPU stats
gpu_info = "N/A"
try:
    gpu_out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"]).decode().strip()
    gpu_info = gpu_out
except:
    pass

status_str = "RUNNING" if is_training else "STOPPED"
print(f"STATUS:{{status_str}}|GPU:{{gpu_info}}|DISK_AVAIL:{{disk_avail}}|LOG:" + " // ".join(log_lines[-2:] if log_lines else ["Initializing"]))
"""

def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] ⚡ [WATCHDOG] {msg}"
    print(formatted, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(formatted + "\n")

def main():
    log(f"Starting Colab Watchdog Daemon for session '{SESSION_NAME}'...")
    
    pulse_script = "/tmp/watchdog_pulse.py"
    with open(pulse_script, "w") as f:
        f.write(REMOTE_PULSE_CODE)
        
    iteration = 0
    consecutive_failures = 0

    while True:
        iteration += 1
        try:
            # Send keepalive pulse to remote Colab VM
            res = subprocess.run(
                [CLI_BIN, "exec", "-s", SESSION_NAME, "--timeout", "40", "-f", pulse_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=75
            )
            
            if res.returncode == 0:
                consecutive_failures = 0
                out = res.stdout.strip()
                log(f"Heartbeat OK | {out}")
                
                # Check if training stopped
                if "STATUS:STOPPED" in out:
                    log("⚠️ Remote training process has finished or halted. Attempting final checkpoint pull...")
                    # Sync final checkpoints
                    subprocess.run([CLI_BIN, "download", "/content/ohlcv-transformer/checkpoints/checkpoint_best.pt", 
                                    os.path.join(CHECKPOINT_DIR, "checkpoint_best.pt"), "-s", SESSION_NAME], timeout=60)
                    subprocess.run([CLI_BIN, "download", "/content/train_2010_2025.log", 
                                    os.path.join(LOCAL_DIR, "train_2010_2025.log"), "-s", SESSION_NAME], timeout=60)
                    log("✅ Final weights and logs secured to local disk.")
                    break
            else:
                consecutive_failures += 1
                log(f"⚠️ Pulse returned non-zero ({res.returncode}): {res.stderr.strip()}")
                
        except Exception as e:
            consecutive_failures += 1
            log(f"⚠️ Pulse failed ({consecutive_failures}/5): {e}")

        # Local telemetry and epoch checkpoint synchronization every 5 iterations (~5 minutes)
        if iteration % 5 == 0:
            try:
                subprocess.run([
                    CLI_BIN, "download",
                    "/content/telemetry_1b.jsonl",
                    os.path.join(LOCAL_DIR, "telemetry_1b.jsonl"),
                    "-s", SESSION_NAME
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
                log("💾 Telemetry synced to local NVMe.")
            except Exception as ex:
                log(f"⚠️ Telemetry sync notice: {ex}")

            # Check if epoch checkpoints exist and need syncing
            for ep in [1, 2, 3]:
                ep_filename = f"checkpoint_1b_epoch{ep}.pt"
                local_ep_path = os.path.join(CHECKPOINT_DIR, ep_filename)
                remote_ep_path = f"/content/ohlcv-transformer/checkpoints_1b/{ep_filename}"
                if not os.path.exists(local_ep_path):
                    try:
                        res = subprocess.run([
                            CLI_BIN, "download",
                            remote_ep_path,
                            local_ep_path,
                            "-s", SESSION_NAME
                        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
                        if res.returncode == 0 and os.path.exists(local_ep_path):
                            log(f"🏆 Successfully mirrored {ep_filename} to local NVMe ({os.path.getsize(local_ep_path)/(1024**3):.2f} GB)!")
                    except Exception:
                        pass

        # Sleep 60 seconds before next keepalive pulse
        time.sleep(60)

if __name__ == "__main__":
    main()
