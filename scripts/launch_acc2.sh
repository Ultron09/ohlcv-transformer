#!/usr/bin/env bash
# ==============================================================================
# ⚡ ULTRON Systems // Account 2 Autonomous GPU Launcher
# Automatically provisions NVIDIA A100/L4 GPU on Account 2 and resumes training
# ==============================================================================

set -e

SESSION_NAME="ohlcv-1b-a100-acc2"
echo "⚡ [ULTRON] Provisioning GPU session '$SESSION_NAME' on Account 2..."

colab2 new -s "$SESSION_NAME" --gpu A100 --high-mem || colab2 new -s "$SESSION_NAME" --gpu L4

echo "⚡ [ULTRON] Session READY. Deploying dependencies and launching Conformer training..."

GH_TOKEN="${GH_TOKEN:-$(gh auth token 2>/dev/null || echo "")}"
HF_TOKEN="${HF_TOKEN:-$(grep -oP 'export HF_TOKEN="\K[^"]+' ~/.bashrc 2>/dev/null || echo "")}"

python3 -c "
import os, subprocess, re

with open('/tmp/setup_launch_acc2.py', 'w') as f:
    f.write('''
import os, subprocess, sys
print('⚡ 1. Hardware Telemetry...')
try:
    print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader']).decode())
except Exception as e:
    print('GPU check error:', e)

print('⚡ 2. Installing dependencies (bitsandbytes, pyarrow, fastparquet, huggingface_hub)...')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyarrow', 'fastparquet', 'huggingface_hub', 'bitsandbytes'], check=True)

print('⚡ 3. Cloning codebase from GitHub (configured for 2010-2023, 3 Epochs)...')
os.system('rm -rf /content/ohlcv-transformer')
clone_url = 'https://${GH_TOKEN}@github.com/AirBorneAI/ohlcv-transformer.git' if '${GH_TOKEN}' else 'https://github.com/AirBorneAI/ohlcv-transformer.git'
out = subprocess.run(['git', 'clone', clone_url, '/content/ohlcv-transformer'], capture_output=True, text=True)
print('Git clone status:', out.returncode)

print('⚡ 4. Launching 1.189B Training (Auto-resuming from Hugging Face checkpoint)...')
if '${HF_TOKEN}':
    os.environ['HF_TOKEN'] = '${HF_TOKEN}'
os.environ['HF_REPO_ID'] = 'Ultron28/ohlcv-transformer'
cmd = [sys.executable, '-u', '/content/ohlcv-transformer/train_1b.py']
log_file = open('/content/train_1b.log', 'w')
p = subprocess.Popen(
    cmd,
    stdout=log_file,
    stderr=subprocess.STDOUT,
    cwd='/content/ohlcv-transformer',
    start_new_session=True,
    close_fds=True
)
print(f'🚀 1.189B Foundation Model Training Resumed on Account 2 | PID: {p.pid}')
''')
"

colab2 exec -s "$SESSION_NAME" -f /tmp/setup_launch_acc2.py

echo "✅ [ULTRON] Account 2 Training Online!"
