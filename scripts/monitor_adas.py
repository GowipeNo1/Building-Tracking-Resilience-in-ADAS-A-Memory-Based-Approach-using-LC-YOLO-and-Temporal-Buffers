import os
import time
import sys
import subprocess

def get_gpu_info():
    try:
        res = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"])
        return res.decode().strip().split(",")
    except:
        return ["N/A", "N/A", "N/A"]

def show_progress():
    while True:
        os.system('cls' if os.name == 'nt' else 'clear')
        print("╔══════════════════════════════════════════════════════╗")
        print("║          ELDRION ADAS NEURAL COMMAND CENTER          ║")
        print("╚══════════════════════════════════════════════════════╝")
        
        # 1. System Health
        gpu_used, gpu_total, gpu_util = get_gpu_info()
        print(f"🖥️  GPU: {gpu_util}% Utilized | MEM: {gpu_used}/{gpu_total} MB")
        
        # 2. Pipeline Status
        log_file = "logs/training.log"
        run_dir = "runs/segment"
        latest_run = ""
        if os.path.exists(run_dir):
            runs = [d for d in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, d))]
            if runs:
                latest_run = os.path.join(run_dir, sorted(runs)[-1])

        print("-" * 54)
        
        # 3. Detailed Telemetry
        if os.path.exists(log_file):
            with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
                if lines:
                    last_lines = [l.strip() for l in lines[-5:] if l.strip()]
                    print("📝 LATEST TELEMETRY:")
                    for l in last_lines:
                        print(f"  > {l[:80]}...")
        
        print("-" * 54)

        # 4. Training Metrics
        if latest_run:
            res_file = os.path.join(latest_run, "results.csv")
            if os.path.exists(res_file):
                with open(res_file, 'r') as f:
                    rows = f.readlines()
                    if len(rows) > 1:
                        cols = rows[0].split(",")
                        last_vals = rows[-1].split(",")
                        epoch = last_vals[0]
                        mAP50 = last_vals[6] if len(last_vals) > 6 else "N/A"
                        print(f"🚀 TRAINING: ACTIVE (Epoch {epoch}/50)")
                        print(f"📊 ACCURACY: mAP@50 = {mAP50}")
            else:
                print("🚀 TRAINING: INITIALIZING (Scanning Dataset...)")
        else:
            print("⏳ STATUS: WAITING FOR START")

        print("══════════════════════════════════════════════════════")
        print("Press Ctrl+C to exit Command Center.")
        time.sleep(3)

if __name__ == "__main__":
    try:
        show_progress()
    except KeyboardInterrupt:
        print("\nCommand Center Offline.")
