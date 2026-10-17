"""
⚡ ULTRON Systems // Autonomous Colab Session Keepalive & 15-Minute Telemetry Daemon
Keeps the remote A100 VM alive and active:
1. Pings remote Colab session every 60 seconds to prevent idle timeout.
2. Formats and logs a consolidated status pulse every 15 minutes.
3. Automatically mirrors remote telemetry and final results upon completion.
"""
import os
import sys
import time
import subprocess
import argparse
from datetime import datetime

parser = argparse.ArgumentParser(description="Colab Keepalive & Telemetry Daemon")
parser.add_argument("--session", default="ohlcv-1b-a100-acc2", help="Colab session name")
parser.add_argument("--cli", default="colab2", help="Colab CLI binary")
parser.add_argument("--interval", type=int, default=60, help="Heartbeat pulse interval in seconds")
parser.add_argument("--report_interval", type=int, default=900, help="Full telemetry report interval in seconds (default 15m = 900s)")
args, _ = parser.parse_known_args()

SESSION_NAME = args.session
CLI_BIN = args.cli
HEARTBEAT_SEC = args.interval
REPORT_SEC = args.report_interval

LOCAL_DIR = "/home/ultron/projects/ohlcv-transformer"
LOG_FILE = os.path.join(LOCAL_DIR, "logs", f"watchdog_{SESSION_NAME}.log")
os.makedirs(os.path.join(LOCAL_DIR, "logs"), exist_ok=True)

PULSE_PAYLOAD = """
import os, subprocess, sys

# Check python processes
ps = subprocess.check_output(['ps', '-ef']).decode()
is_eval = 'eval_paper_suite.py' in ps
is_train = 'train_1b.py' in ps

# GPU stats
gpu_info = 'N/A'
try:
    gpu_out = subprocess.check_output([
        'nvidia-smi', 
        '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw', 
        '--format=csv,noheader,nounits'
    ]).decode().strip()
    gpu_info = gpu_out
except:
    pass

# Log tail
eval_log = '/content/eval_paper_suite.log'
log_tail = []
if os.path.exists(eval_log):
    sz = os.path.getsize(eval_log)
    with open(eval_log, 'rb') as f:
        f.seek(max(0, sz - 4096))
        lines = f.read().decode('utf-8', errors='ignore').splitlines()
        log_tail = [l.strip() for l in lines if l.strip()]

status = 'EVALUATING' if is_eval else ('TRAINING' if is_train else 'IDLE')
print(f"STATUS:{status}|GPU:{gpu_info}|TAIL:" + " /// ".join(log_tail[-3:] if log_tail else ['Initializing']))
"""

def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] ⚡ [ULTRON KEEPALIVE] {msg}"
    print(formatted, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(formatted + "\n")

def get_cu_balance() -> str:
    try:
        out = subprocess.check_output([CLI_BIN, "usage"], stderr=subprocess.DEVNULL, text=True)
        for line in out.splitlines():
            if "Current balance:" in line:
                return line.strip()
    except Exception:
        pass
    return "N/A"

def main():
    log(f"Starting Keepalive & Telemetry Daemon for session '{SESSION_NAME}' (Pulse: {HEARTBEAT_SEC}s | Report: {REPORT_SEC//60}m)...")
    
    pulse_script = "/tmp/keepalive_pulse.py"
    with open(pulse_script, "w") as f:
        f.write(PULSE_PAYLOAD)
        
    last_report_time = 0
    consecutive_fails = 0

    while True:
        now = time.time()
        try:
            res = subprocess.run(
                [CLI_BIN, "exec", "-s", SESSION_NAME, "--timeout", "45", "-f", pulse_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60
            )
            
            if res.returncode == 0:
                consecutive_fails = 0
                out = res.stdout.strip()
                
                # Check if it is time for the 15-minute consolidated report
                if now - last_report_time >= REPORT_SEC:
                    last_report_time = now
                    cu = get_cu_balance()
                    log("═════════════════════════════════════════════════════════════════")
                    log(f"🕒 15-MINUTE TELEMETRY SUMMARY | {cu}")
                    log(f"📊 State: {out}")
                    log("═════════════════════════════════════════════════════════════════")
                else:
                    # Quick heartbeat log
                    status_part = out.split("|")[0] if "|" in out else out
                    # Print brief heartbeat indicator without spamming
                    with open(LOG_FILE, "a") as f:
                        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 💓 Pulse OK | {status_part}\n")

                # If eval has completed and is now IDLE after having run
                if "STATUS:IDLE" in out and os.path.exists(pulse_script):
                    # Check if results json exists remotely and pull it
                    subprocess.run([
                        CLI_BIN, "download", 
                        "/content/logs/oos_evaluation_results.json",
                        os.path.join(LOCAL_DIR, "logs", "oos_evaluation_results.json"),
                        "-s", SESSION_NAME
                    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
            else:
                consecutive_fails += 1
                log(f"⚠️ Pulse non-zero ({res.returncode}): {res.stderr.strip()}")
                
        except Exception as e:
            consecutive_fails += 1
            log(f"⚠️ Pulse error ({consecutive_fails}/5): {e}")

        time.sleep(HEARTBEAT_SEC)

if __name__ == "__main__":
    main()
