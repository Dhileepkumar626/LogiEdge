# Hardware Selection & Justification (Component B)

## Executive Decision: Raspberry Pi 5 + Raspberry Pi AI HAT+

We select the **Raspberry Pi 5 (4 GB RAM)** paired with the **Raspberry Pi AI HAT+ (Hailo-8L NPU, 13 TOPS)** as the edge compute platform for the LogiEdge deployment across FreightBridge's fleet.

---

## B1 – The Constraint Triangle (Performance, Power, Cost)

Selecting an edge hardware platform requires resolving the trade-offs across three competing vertices: **Inference Performance**, **Operational Power Budget**, and **Fleet Lifecycle Cost**, constrained by platform software operability.

| Platform Dimension | Raspberry Pi 5 + AI HAT+ | NVIDIA Jetson Orin Nano Super | STM32H7 Microcontroller (MCU) |
|---|---|---|---|
| **AI / Compute Capability** | 13 TOPS Hailo-8L NPU + Quad-core Cortex-A76 (2.4 GHz) | 67 INT8 TOPS (Ampere GPU + 6× A78AE) | Cortex-M7 @ 480 MHz (~0.5 GFLOP/s) |
| **Active Power Consumption** | ~7.5 W (Edge Box combined) | 15 W (Carrier board + module) | 0.4 W |
| **Compliance with 10 W Budget** | **COMPLIANT** (25% thermal headroom) | **NON-COMPLIANT** (Exceeds by 50%) | **COMPLIANT** (Negligible draw) |
| **Unit Hardware Cost** | ₹15,000 (SBC + HAT + Enclosure) | ₹45,000 (Module + Carrier + Thermal) | ₹3,500 (Custom PCB assembly) |
| **Pilot Fleet Cost (85 units)** | ₹12.75 lakh | ₹38.25 lakh | ₹2.98 lakh |
| **Full Fleet Cost (265 units)**| ₹39.75 lakh | ₹119.25 lakh (₹1.19 crore) | ₹9.28 lakh |
| **Operating System Support** | Full Linux (Raspberry Pi OS 64-bit) | Linux (NVIDIA JetPack / Ubuntu 22.04) | Bare-metal / FreeRTOS (No Linux) |
| **Container & MLOps Stack** | **Supported** (Docker, Compose, Ansible) | **Supported** (Docker, Jetson Container) | **Unsupported** (Cannot run Docker) |
| **Local Messaging & Store/Fwd**| **Supported** (Native Mosquitto 2.x) | **Supported** (Native Mosquitto 2.x) | **Unsupported** (Limited SRAM queue) |
| **Runtime Model Deployment** | TFLite INT8 / HailoRT | TensorRT / ONNX Runtime | STM32 X-CUBE-AI (C-code export) |
| **Drift Monitoring (PSI)** | Local daemon (`drift_monitor.py`) | Local daemon | Requires upstream offload |

### Engineering Decision Rationale

1. **Power Budget is the Non-Negotiable Gate:** The auxiliary electrical system of refrigerated commercial trailers provides an isolated 12 V DC bus with a maximum allowable continuous draw of 10 W per telematics enclosure to prevent battery draining during engine-off staging. The **NVIDIA Jetson Orin Nano Super** operates at a 15 W TDP (peaking at ~20 W under surge loads), immediately violating the vehicle electrical harness specification and risking thermal runaway in unventilated cab environments. It is therefore eliminated.

2. **Operability & MLOps over Pure Silicon Cost:** The **STM32H7 microcontroller** represents the lowest unit acquisition cost (saving ₹11,500 per vehicle; ₹30.47 lakh across 265 trucks). While its 2 MB Flash and 1 MB SRAM comfortably accommodate our 3.6 KB INT8 quantized neural network, it cannot run the necessary system software stack. Specifically:
   - It cannot execute containerized Docker microservices, necessitating monolithic firmware re-flashing over JTAG/SWD or complex custom bootloaders for updates.
   - It lacks local persistent disk storage to run Mosquitto with transactional QoS 1 disk queues, destroying the store-and-forward architecture required during 35–90 minute cellular blackouts.
   - It cannot run automated Ansible configuration playbooks or the continuous PSI drift detection service.
   - It provides zero computational headroom for planned post-pilot enhancements, such as on-truck FFT vibration spectrum generation across 500 Hz continuous 3-axis streams.

3. **Performance Headroom and Fleet Scalability:** The **Raspberry Pi 5 + AI HAT+** satisfies all operational criteria. The Quad-core Cortex-A76 executes our current INT8 model in **0.043 ms** (achieving ~100,000× latency headroom against our 40-second inference budget). Furthermore, the bundled Hailo-8L NPU provides 13 TOPS of neural acceleration at negligible power (< 1.5 W additional draw), ensuring that subsequent deployment phases involving multi-compartment refrigerated tracking, live multi-channel acoustic monitoring, or vision-based cargo inspection can be onboarded via standard Docker updates without hardware retrofitting.

---

## B2 – Arithmetic Intensity & Roofline Analysis (Raspberry Pi 5 CPU)

To characterize workload execution efficiency and identify performance bottlenecks on the edge CPU, we formulate the Arithmetic Intensity and evaluate it against the hardware Roofline boundary.

### Architectural Parameters (Quad-Core Cortex-A76 @ 2.4 GHz)
- **Peak Floating-Point Compute Performance ($P_{\text{peak}}$):** $16.0\text{ GFLOP/s}$ (using NEON FP32 execution units)
- **Peak Memory Bandwidth ($B_{\text{mem}}$):** $12.0\text{ GB/s}$ (LPDDR4X-4267 quad-channel memory bus)

### Workload Characteristics (Baseline Cold-Chain Classifier)
- **Total Workload Compute ($W$):** $45.0\text{ MFLOP}$ ($4.5 \times 10^7\text{ FLOPs}$)
- **Total Memory Traffic ($Q$):** $18.0\text{ MB}$ ($1.8 \times 10^7\text{ bytes}$ layer activations and parameter streaming)

### Roofline Calculation

1. **Arithmetic Intensity (AI):**
   $$\text{AI} = \frac{\text{Computational Work } (W)}{\text{Memory Traffic } (Q)} = \frac{45.0\text{ MFLOP}}{18.0\text{ MB}} = 2.50\text{ FLOP/byte}$$

2. **Machine Ridge Point ($\text{AI}_{\text{ridge}}$):**
   $$\text{AI}_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{mem}}} = \frac{16.0\text{ GFLOP/s}}{12.0\text{ GB/s}} \approx 1.33\text{ FLOP/byte}$$

3. **Execution Regime Classification:**
   $$\text{AI } (2.50\text{ FLOP/byte}) > \text{AI}_{\text{ridge}} (1.33\text{ FLOP/byte}) \implies \mathbf{Compute\text{-}Bound}$$

```
Compute Throughput
      ^
16.0  |------------------------------------- Peak Compute (16 GFLOP/s)
GFLOP |              /                      * Current Operating Point (AI=2.5, 16 GFLOP/s)
 /s   |             /
      |            /
      |           /
      |          / <- Memory Bandwidth Slope (12 GB/s)
      |         /
      +--------+----------------------------> Arithmetic Intensity (FLOP/byte)
              1.33                         2.50
          (Ridge Point)                (LogiEdge AI)
```

4. **Attainable Performance & Minimum Execution Latency:**
   $$P_{\text{attainable}} = \min\left(P_{\text{peak}},\, \text{AI} \times B_{\text{mem}}\right) = \min\left(16.0,\, 2.50 \times 12.0\right) = \min(16.0,\, 30.0) = 16.0\text{ GFLOP/s}$$

   $$t_{\text{compute}} = \frac{W}{P_{\text{peak}}} = \frac{4.5 \times 10^7\text{ FLOP}}{1.6 \times 10^{10}\text{ FLOP/s}} = 2.81\text{ ms}$$
   $$t_{\text{memory}} = \frac{Q}{B_{\text{mem}}} = \frac{1.8 \times 10^7\text{ bytes}}{1.2 \times 10^{10}\text{ bytes/s}} = 1.50\text{ ms}$$

### Engineering Implications of the Compute-Bound Finding

Because the baseline model operates strictly in the **compute-bound** regime ($2.50 > 1.33$):
- **Memory Bandwidth Optimizations are Ineffective:** Enhancing LPDDR4 memory frequency or implementing cache tiling yields negligible latency reductions because the memory bus is idle for nearly half the execution cycle ($t_{\text{memory}} < t_{\text{compute}}$).
- **Targeting Compute Reduction via Model Optimization:** To accelerate execution, optimization must either decrease total FLOPs or raise arithmetic execution throughput:
  1. **INT8 Post-Training Quantization (PTQ):** Translates 32-bit floating-point Multiply-Accumulate (MAC) operations into 8-bit integer SIMD instructions. ARM NEON execution units process 4× INT8 operations per cycle relative to FP32, increasing peak execution throughput up to ~64 GOP/s while reducing memory traffic fourfold.
  2. **Structured Neuron Pruning:** Physically excising 35.4% of the hidden neurons directly removes the corresponding column and row slices in the weight matrices, reducing total MAC operations by ~35% without incurring sparse matrix overhead.
  3. **Hailo-8L Offload:** For multi-compartment scaling, delegating inference to the dedicated 13 TOPS neural coprocessor removes all CPU compute contention, lowering power consumption and freeing Cortex-A76 cores for time-series filtering and drift monitoring.
