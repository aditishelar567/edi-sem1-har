"""
Missing-Modality Robust Human Activity Recognition (HAR)
Master Launcher Script

- Ensures trained model checkpoints exist (auto-trains if absent)
- Boots the production FastAPI server on http://127.0.0.1:8000
- Opens the interactive Web Dashboard in the user's default browser
"""

import os
import sys
import webbrowser
import threading
import time
import uvicorn

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

def check_and_train():
    models_dir = os.path.join(CURRENT_DIR, "models")
    naive_pt = os.path.join(models_dir, "naive_model.pt")
    robust_pt = os.path.join(models_dir, "robust_model.pt")
    metrics_json = os.path.join(models_dir, "metrics.json")

    if not (os.path.exists(naive_pt) and os.path.exists(robust_pt) and os.path.exists(metrics_json)):
        print("[!] Model checkpoints or metrics missing. Initiating training pipeline...")
        from ml.train import train
        train()
    else:
        print("[+] Model checkpoints and benchmarks verified in models/")

def open_browser():
    time.sleep(1.2)
    url = "http://127.0.0.1:8000"
    print(f"[*] Opening browser to {url} ...")
    webbrowser.open(url)

def main():
    print("="*65)
    print("  MISSING-MODALITY ROBUST HUMAN ACTIVITY RECOGNITION (HAR)")
    print("  Fault-Tolerant Neural Fusion Simulator & Real-Time ML Engine")
    print("="*65)

    check_and_train()

    # Open browser in a background thread once server starts
    threading.Thread(target=open_browser, daemon=True).start()

    print("[*] Launching FastAPI backend server on http://127.0.0.1:8000 ...")
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, log_level="info", reload=False)

if __name__ == "__main__":
    main()
