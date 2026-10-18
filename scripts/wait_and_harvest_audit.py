"""
Monitors the remote Round-2 Scientific Audit on L4 until completion,
downloads logs/round2_reviewer_audit.json, and immediately stops the Colab VM.
"""
import os
import time
import subprocess

SESSION = "ohlcv-audit"
CHECK_CODE = """
import os, subprocess
ps = subprocess.check_output(['ps', '-ef']).decode()
running = 'round2_reviewer_audit.py' in ps
done = os.path.exists('/content/ohlcv-transformer/logs/round2_reviewer_audit.json')
tail_str = ''
log_p = '/content/ohlcv-transformer/audit_run.log'
if os.path.exists(log_p):
    sz = os.path.getsize(log_p)
    with open(log_p, 'rb') as f:
        f.seek(max(0, sz - 2048))
        lines = [l.strip() for l in f.read().decode('utf-8', errors='ignore').splitlines() if l.strip() and 'Downloading' not in l and '%|' not in l]
        tail_str = ' // '.join(lines[-3:])
print(f"RUNNING:{running}|DONE:{done}|TAIL:{tail_str}")
"""

with open("/tmp/poll_audit2.py", "w") as f:
    f.write(CHECK_CODE)

print(f"🚀 Starting monitor for session '{SESSION}'...", flush=True)

while True:
    try:
        res = subprocess.run(
            ["colab2", "exec", "-s", SESSION, "--timeout", "40", "-f", "/tmp/poll_audit2.py"],
            capture_output=True, text=True, timeout=60
        )
        out = res.stdout.strip()
        print(f"[{time.strftime('%H:%M:%S')}] {out}", flush=True)
        if "DONE:True" in out:
            print("✅ Audit complete! Downloading round2_reviewer_audit.json...", flush=True)
            subprocess.run([
                "colab2", "download",
                "/content/ohlcv-transformer/logs/round2_reviewer_audit.json",
                "logs/round2_reviewer_audit.json",
                "-s", SESSION
            ], check=True)
            print("🛑 Terminating remote L4 VM immediately to preserve Compute Units...", flush=True)
            subprocess.run(["colab2", "stop", "-s", SESSION], check=False)
            print("🏆 Harvest & VM Termination Complete!", flush=True)
            break
        if "RUNNING:False" in out and "DONE:False" in out:
            print("⚠️ Process stopped before completion! Fetching log...", flush=True)
            subprocess.run([
                "colab2", "download",
                "/content/ohlcv-transformer/audit_run.log",
                "logs/round2_audit_error.log",
                "-s", SESSION
            ], check=False)
            break
    except Exception as e:
        print(f"Poll notice: {e}", flush=True)
    time.sleep(30)
