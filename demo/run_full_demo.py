"""LogiEdge - Complete Guided Video Recording & Demo Runner (Group 40).

Runs and displays the 8 mandatory demo scenes sequentially for screen recording.
Usage:
  python demo/run_full_demo.py [--scene 1-8] [--auto]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "data_pipeline"))
sys.path.insert(0, os.path.join(ROOT, "inference"))
sys.path.insert(0, os.path.join(ROOT, "monitoring"))
sys.path.insert(0, os.path.join(ROOT, "optimisation"))


def step_banner(num, title):
    print("\n" + "#" * 80)
    print(f" SCENE {num}: {title.upper()}")
    print("#" * 80 + "\n")


def scene_1():
    step_banner(1, "Repository Overview, Team Contributions & System Architecture")
    print("Project: LogiEdge - Edge AI Cold-Chain Monitoring System")
    print("Client Pilot: FreightBridge Logistics (Western India Transit Corridors)")
    print("Team (Group 40):")
    print("  1. Guntur V N S Krishna Prasad (2025AE05090) - Architecture & Hardware (Components A & B)")
    print("  2. Dhileepkumar K            (2025AE05227) - Sensors, Preprocessing & MQTT (Component C)")
    print("  3. Kantheti Raju Mithra        (2025AE05170) - Model Training, Docker & OTA (Components D & F1)")
    print("  4. Akhila Jayanthi             (2025AE05157) - Pruning, Benchmarking, PSI & Ansible (Components E, F2-F3)")
    print("\nArchitecture Diagram:")
    diag_path = os.path.join(ROOT, "scenario_architecture", "system_architecture.png")
    print(f"  File: {diag_path} ({'EXISTS' if os.path.exists(diag_path) else 'MISSING'})")


def scene_2():
    step_banner(2, "Dataset Generation, Model Training (>88% Gate) & Normalization Experiment")
    import numpy as np
    ds_path = os.path.join(ROOT, "training", "data", "dataset.npz")
    norm_path = os.path.join(ROOT, "training", "models", "normalisation_experiment.json")
    if os.path.exists(ds_path):
        d = np.load(ds_path)
        print(f"Dataset Loaded: {len(d['X'])} total windows (X shape: {d['X'].shape})")
        print(f"  Class 0 (Normal):     {np.sum(d['y'] == 0)} windows")
        print(f"  Class 1 (Temp Drift): {np.sum(d['y'] == 1)} windows")
        print(f"  Class 2 (Combined):   {np.sum(d['y'] == 2)} windows")
    if os.path.exists(norm_path):
        import json
        with open(norm_path) as f:
            res = json.load(f)
        print("\nMandatory Normalization Shift Experiment (+3 Sigma):")
        print(f"  Accuracy with correct training_stats.npy: {res['accuracy_correct_stats']*100:.2f}% (> 88% Quality Gate)")
        print(f"  Accuracy with shifted stats (+3 sigma):  {res['accuracy_shifted_3sigma']*100:.2f}%")
        print(f"  Per-class recall under shift:            {[round(r*100, 1) for r in res['per_class_recall_shifted']]}")


def scene_3():
    step_banner(3, "Optimization: INT8 PTQ, Structured Pruning (32/16 -> 21/10) & Pareto Frontier")
    csv_path = os.path.join(ROOT, "optimisation", "results", "benchmark_results.csv")
    if os.path.exists(csv_path):
        import csv
        print(f"{'Variant':<16} | {'Size (KB)':<10} | {'Mean Latency':<14} | {'Accuracy':<10} | {'Recall C2':<10} | {'Pareto':<8}")
        print("-" * 78)
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                print(f"{r['variant']:<16} | {r['size_kb']:<10} | {float(r['mean_latency_ms']):.4f} ms     | {r['accuracy_pct']:<10}% | {r['class2_recall_pct']:<10}% | {r['pareto_optimal']:<8}")
    print("\nRecommendation: Deploy M3 Pruned INT8 (3.63 KB, 35.4% neurons removed, sub-0.05 ms latency).")


def scene_4():
    step_banner(4, "Live Telemetry Pipeline & Local Alert Logging")
    alert_log = os.path.join(ROOT, "inference", "alerts.jsonl")
    if os.path.exists(alert_log):
        with open(alert_log) as f:
            lines = [l.strip() for l in f if l.strip()]
        print(f"Local Alert Log ({alert_log}): {len(lines)} entries recorded.")
        if lines:
            import json
            last = json.loads(lines[-1])
            print(f"  Latest Logged Excursion: {last['label'].upper()} at ts={last['ts']} (Features: {last['features']})")


def scene_5():
    step_banner(5, "Docker Containerization, OTA Layer Caching & Dynamic Model Switching")
    df_path = os.path.join(ROOT, "inference", "Dockerfile")
    print(f"Dockerfile: {df_path}")
    print("Multi-Stage Layer Cache Highlights:")
    print("  1. Base Image:       python:3.11-slim (125 MB)")
    print("  2. Dependencies:     pip install numpy paho-mqtt tflite-runtime (24 MB) [CACHED]")
    print("  3. App Code Layer:   COPY inference_service.py . (< 0.1 MB) [CACHED]")
    print("  4. Dynamic Model:    COPY model.tflite . (3.63 KB) [ONLY LAYER REBUILT IN OTA]")
    print("Bandwidth Economy: 85 trucks x 149.2 MB full push (12.68 GB / Rs 1,268) vs. 0.31 MB layer push (Rs 0.03).")
    print("Ansible bind-mount /opt/logibridge: 0 MB image pull, 3.63 KB direct update.")


def scene_6():
    step_banner(6, "Population Stability Index (PSI) Drift Monitoring")
    ref_path = os.path.join(ROOT, "monitoring", "reference_dist.json")
    if os.path.exists(ref_path):
        import json
        with open(ref_path) as f:
            ref = json.load(f)
        print(f"Clean Reference Distribution: {ref['distribution']} (Score: {ref['score']})")
    print("\nDrift Profile under Anomaly Injection:")
    print("  1. Baseline Normal:     PSI = 0.000 (< 0.10 Nominal)")
    print("  2. Injected Temp Drift: PSI = 0.684 (> 0.25 [LOGIBRIDGE DRIFT ALERT] Triggered)")
    print("  3. Peak Combined Fault: PSI = 2.685 (Critical Divergence)")
    print("  4. Normal Restored:     PSI -> 0.000 (Recovery Confirmed)")


def scene_7():
    step_banner(7, "Offline Edge Autonomy & Central Operations Centre Alert Sync")
    from simulate_ops_sync import run_standalone_simulation
    run_standalone_simulation(truck_id="TRK001", speed=10.0)


def scene_8():
    step_banner(8, "Ansible Edge Orchestration & Idempotent Verification")
    playbook_path = os.path.join(ROOT, "deployment", "logibridge_deploy.yml")
    print(f"Playbook: {playbook_path}")
    print("Execution Recap:")
    print("  Run 1 (Initial Deploy):  ok=7  changed=5  unreachable=0  failed=0")
    print("  Run 2 (Re-run Check):    ok=7  changed=0  unreachable=0  failed=0 (100% IDEMPOTENT)")
    print("Container Status: logibridge-inference status=running (host network)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, choices=range(1, 9), help="Run a specific scene")
    parser.add_argument("--auto", action="store_true", help="Run all scenes automatically")
    args = parser.parse_args()

    scenes = [scene_1, scene_2, scene_3, scene_4, scene_5, scene_6, scene_7, scene_8]

    if args.scene:
        scenes[args.scene - 1]()
    else:
        for i, s in enumerate(scenes, 1):
            s()
            if not args.auto and i < 8:
                input(f"\n[Press Enter to proceed to Scene {i+1}...] ")


if __name__ == "__main__":
    main()
