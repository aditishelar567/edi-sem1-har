"""
Verification test script for Missing-Modality Robust HAR Full-Stack System
"""

import requests
import json
import time

BASE_URL = "http://127.0.0.1:8000"

def test_endpoints():
    print("[*] 1. Testing GET /api/health ...")
    r = requests.get(f"{BASE_URL}/api/health")
    assert r.status_code == 200, f"Health check failed: {r.text}"
    health = r.json()
    print(f"    Health: status={health['status']}, naive_loaded={health['naive_loaded']}, robust_loaded={health['robust_loaded']}")
    assert health['naive_loaded'] and health['robust_loaded'], "Models not loaded!"

    print("\n[*] 2. Testing GET /api/activities ...")
    r = requests.get(f"{BASE_URL}/api/activities")
    assert r.status_code == 200
    activities = r.json()["activities"]
    print(f"    Loaded {len(activities)} activities: {[a['name'] for a in activities]}")

    print("\n[*] 3. Testing GET /api/benchmarks ...")
    r = requests.get(f"{BASE_URL}/api/benchmarks")
    assert r.status_code == 200
    bench = r.json()
    for sc_name, sc_data in bench.get("scenarios", {}).items():
        print(f"    {sc_data['title']}: Naive={sc_data['naive']['accuracy']}%, Robust={sc_data['robust']['accuracy']}% (Gain: {sc_data['accuracy_gain']}%)")

    print("\n[*] 4. Testing POST /api/predict under 3 scenarios ...")
    # Fetch a synthetic sample for Walking (0)
    sample_res = requests.get(f"{BASE_URL}/api/synthetic-sample/0")
    sample = sample_res.json()

    # Scenario A: Full Modalities
    payload_full = {
        "acc": sample["acc"],
        "gyro": sample["gyro"],
        "acc_connected": True,
        "gyro_connected": True,
        "acc_noise": 0.0,
        "gyro_noise": 0.0,
        "activity_id": 0
    }
    r = requests.post(f"{BASE_URL}/api/predict", json=payload_full)
    assert r.status_code == 200
    pred = r.json()
    print(f"    Full Modality -> Target: Walking")
    print(f"      Model A (Naive) : {pred['naive']['prediction']} ({pred['naive']['confidence']}%) - {pred['naive']['status']}")
    print(f"      Model B (Robust): {pred['robust']['prediction']} ({pred['robust']['confidence']}%) - {pred['robust']['route_mode']} (alpha={pred['robust']['alpha']}, beta={pred['robust']['beta']})")

    # Scenario B: Missing Gyroscope (Gyro Offline)
    payload_no_gyro = {
        "acc": sample["acc"],
        "gyro": sample["gyro"],
        "acc_connected": True,
        "gyro_connected": False,
        "acc_noise": 0.0,
        "gyro_noise": 0.0,
        "activity_id": 0
    }
    r = requests.post(f"{BASE_URL}/api/predict", json=payload_no_gyro)
    assert r.status_code == 200
    pred = r.json()
    print(f"    Missing Gyro -> Target: Walking")
    print(f"      Model A (Naive) : {pred['naive']['prediction']} ({pred['naive']['confidence']}%) - {pred['naive']['status']}")
    print(f"      Model B (Robust): {pred['robust']['prediction']} ({pred['robust']['confidence']}%) - {pred['robust']['route_mode']} (alpha={pred['robust']['alpha']}, beta={pred['robust']['beta']})")

    # Scenario C: Missing Accelerometer (Acc Offline)
    payload_no_acc = {
        "acc": sample["acc"],
        "gyro": sample["gyro"],
        "acc_connected": False,
        "gyro_connected": True,
        "acc_noise": 0.0,
        "gyro_noise": 0.0,
        "activity_id": 0
    }
    r = requests.post(f"{BASE_URL}/api/predict", json=payload_no_acc)
    assert r.status_code == 200
    pred = r.json()
    print(f"    Missing Accel -> Target: Walking")
    print(f"      Model A (Naive) : {pred['naive']['prediction']} ({pred['naive']['confidence']}%) - {pred['naive']['status']}")
    print(f"      Model B (Robust): {pred['robust']['prediction']} ({pred['robust']['confidence']}%) - {pred['robust']['route_mode']} (alpha={pred['robust']['alpha']}, beta={pred['robust']['beta']})")

    print("\n[*] 5. Testing POST /api/evaluate-batch ...")
    batch_req = {
        "num_samples": 60,
        "acc_connected": True,
        "gyro_connected": False,
        "noise_level": 0.0
    }
    r = requests.post(f"{BASE_URL}/api/evaluate-batch", json=batch_req)
    assert r.status_code == 200
    batch_res = r.json()
    print(f"    Batch Test (No Gyro) across {batch_res['total_tested']} samples:")
    print(f"      Naive Accuracy : {batch_res['naive_accuracy']}%")
    print(f"      Robust Accuracy: {batch_res['robust_accuracy']}% (+{batch_res['accuracy_gain']}%)")

    print("\n[*] 6. Testing GET / (Frontend Dashboard) ...")
    r = requests.get(f"{BASE_URL}/")
    assert r.status_code == 200
    assert "Robust Multi-Modal HAR System" in r.text
    print("    Frontend HTML loaded successfully!")

    print("\n" + "="*50)
    print("  ALL SYSTEM CHECKS PASSED WITH 100% SUCCESS!")
    print("="*50)

if __name__ == "__main__":
    test_endpoints()
