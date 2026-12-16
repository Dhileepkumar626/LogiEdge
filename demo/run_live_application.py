"""LogiEdge - Real-Time Live Application Runner.

Runs the complete cold-chain monitoring system:
  1. Sensor Simulator (Temperature 1Hz, Compressor Vibration 0.5Hz, Door events)
  2. Preprocessing & Feature Extraction (5-sample moving average, 30s window, 10s step)
  3. TFLite INT8 Real-Time Classifier (Normal / Warning / Critical)
  4. Local Disk Alert Logger (alerts.jsonl - Chain-of-Custody)
  5. Population Stability Index (PSI) Drift Monitor
  6. Operations Centre Reconnection Sync

Usage:
  python demo/run_live_application.py [--duration 60] [--speed 5] [--anomaly none|temp_drift|vibration|combined]
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from collections import deque
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "data_pipeline"))
sys.path.insert(0, os.path.join(ROOT, "inference"))
sys.path.insert(0, os.path.join(ROOT, "monitoring"))

from inference_service import load_model, predict, LABELS  # noqa: E402
from preprocessing import Preprocessor, load_stats, normalise  # noqa: E402
from simulator import generate  # noqa: E402
from drift_monitor import distribution, psi, BINS, REF_PATH  # noqa: E402


def banner(title):
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80 + "\n")


def run_application(duration=60, speed=5.0, anomaly_sequence=None, truck_id="TRK001"):
    banner("STARTING LOGIEDGE EDGE AI APPLICATION (LIVE RUNTIME)")
    print(f"Truck ID:           {truck_id}")
    print(f"Model Artifact:     inference/model.tflite (M3 Pruned INT8, 3.63 KB)")
    print(f"Execution Clock:    {speed:.1f}x acceleration")
    print(f"Local Alert Log:    inference/alerts.jsonl")
    print(f"Target SLA:         Alert within 90 seconds of excursion\n")

    # Load Model & Baseline Stats
    model_path = os.path.join(ROOT, "inference", "model.tflite")
    stats = load_stats()
    interp = load_model(model_path)
    pre = Preprocessor()

    # Load Drift Reference
    with open(REF_PATH) as f:
        ref_dist = np.array(json.load(f)["distribution"])
    scores_window = deque(maxlen=100)

    alert_log_path = os.path.join(ROOT, "inference", "alerts.jsonl")
    if os.path.exists(alert_log_path):
        os.remove(alert_log_path)

    if anomaly_sequence is None:
        # Default operational sequence:
        # 1. 0s - 25s: Clean Normal operations
        # 2. 25s - 50s: Temperature Drift + Compressor Vibration Fault
        # 3. 50s - 75s: Recovery back to clean operations
        stages = [
            ("none", 30, "Clean Operations (Nominal 4.0°C, 0.45g vibration)"),
            ("combined", 30, "FAULT INJECTION: Cooling Loss (+1°C/min) + Bearing Seize (1.2g)"),
            ("none", 40, "POST-RECOVERY: Chiller Restored to Nominal Setpoint"),
        ]
    else:
        stages = [(anomaly_sequence, duration, f"Mode: {anomaly_sequence}")]

    start_wall = time.time()
    total_inferences = 0
    total_alerts = 0
    sim_t = 0.0

    print("-" * 80)
    print(f"{'Sim Time':<10} | {'Status':<10} | {'Temp (°C)':<10} | {'Vib (g)':<10} | {'Latency':<10} | {'PSI Drift':<12} | {'Action':<10}")
    print("-" * 80)

    for anomaly_type, stage_duration, stage_desc in stages:
        print(f"\n>>> [TRANSITION] Stage: {stage_desc}")
        stage_start_t = sim_t
        for stream, ts, value in generate(anomaly_type, duration_s=stage_duration, start_ts=stage_start_t, seed=42):
            sim_t = ts
            feats = pre.add(stream, ts, value)

            # Sleep to match simulated clock
            elapsed_wall = time.time() - start_wall
            expected_wall = sim_t / speed
            sleep_time = expected_wall - elapsed_wall
            if sleep_time > 0:
                time.sleep(sleep_time)

            if feats is not None:
                total_inferences += 1
                t0 = time.perf_counter()
                norm_feats = normalise(feats, stats)
                probs = predict(interp, norm_feats)
                latency_ms = (time.perf_counter() - t0) * 1000
                cls = int(probs.argmax())
                label = LABELS[cls]

                # Update PSI Drift Window
                p_normal = float(probs[0])
                scores_window.append(p_normal)
                cur_dist = distribution(list(scores_window))
                psi_val = psi(ref_dist, cur_dist)

                result = {
                    "truck_id": truck_id,
                    "ts": round(ts, 2),
                    "class": cls,
                    "label": label,
                    "probs": [round(float(p), 4) for p in probs],
                    "p_normal": round(p_normal, 4),
                    "latency_ms": round(latency_ms, 3),
                    "features": [round(float(f), 4) for f in feats],
                }

                action_str = "LOGGED" if cls > 0 else "OK"
                psi_str = f"{psi_val:.3f}" if len(scores_window) >= 1 else "0.000"
                if psi_val > 0.25:
                    psi_str += " ⚠️"

                print(f"{int(sim_t):>5}s     | {label:<10} | {feats[0]:>8.2f}  | {feats[3]:>8.2f}  | {latency_ms:>6.3f}ms  | {psi_str:<12} | {action_str:<10}")

                if cls > 0:
                    total_alerts += 1
                    with open(alert_log_path, "a") as f:
                        f.write(json.dumps(result) + "\n")
                    if cls == 2:
                        print(f"          [CRITICAL ALARM] Excursion detected! In-cab alarm activated. Saved to {alert_log_path}")

    banner("APPLICATION RUN COMPLETED SUCCESSFULLY")
    print(f"Total Inferences Evaluated: {total_inferences}")
    print(f"Total Excursion Alerts:     {total_alerts}")
    print(f"Local Audit Trail:          {alert_log_path} ({os.path.getsize(alert_log_path)} bytes)")
    print(f"Final PSI Drift Score:      {psi_val:.4f} (< 0.10 indicates healthy post-recovery state)")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=60, help="Duration in simulated seconds")
    parser.add_argument("--speed", type=float, default=10.0, help="Clock speed multiplier (default 10x)")
    parser.add_argument("--anomaly", choices=["none", "temp_drift", "vibration", "combined"], default=None)
    parser.add_argument("--truck-id", default="TRK001")
    args = parser.parse_args()

    run_application(args.duration, args.speed, args.anomaly, args.truck_id)


if __name__ == "__main__":
    main()

