# Report Notes & Measured Telemetry Data (LogiEdge Group 40)

> Reference data and measured quantitative metrics for the comprehensive Final Report (`GROUP40_LogiEdge_Final.pdf`). All latency, memory, accuracy, and PSI metrics represent actual measured runs on the deployment host.

---

## Section 3 – 10-Stage Edge ML Pipeline Mapping (Standard Edge MLOps Lifecycle)

| Stage # | Edge ML Pipeline Stage | Implementation in LogiEdge Architecture |
|---|---|---|
| **1** | **Multi-Modal Sensor Ingestion & Simulation** | `data_pipeline/simulator.py` simulates refrigerated container telemetry: continuous temperature (1 Hz, $\mathcal{N}(4.0, 0.3)$ °C), compressor 3-axis vibration RMS (0.5 Hz, $\mathcal{N}(0.45, 0.05)$ g), and discrete door access events (`OPEN`/`CLOSE`). |
| **2** | **Edge Message Broker & QoS Routing** | Local Mosquitto 2.x broker deployed on the vehicle (`localhost:1883`). Implements structured hierarchical topic tree `logibridge/trucks/{id}/sensors/*` with QoS 0 for periodic streams and QoS 1 for discrete safety-critical events. |
| **3** | **Streaming Filtering & Temporal Windowing** | `data_pipeline/preprocessing.py` executes a 5-sample moving average smoothing filter to remove sensor noise spikes, structured into a 30-second sliding evaluation window with a 10-second stride step. |
| **4** | **Multi-Modal Feature Extraction & Z-Score Normalization** | Extracts 6-dimensional feature vector: 3 thermal features (mean, std dev, rate of temperature change °C/min via least-squares polynomial fit) and 3 kinematic features (vibration RMS, peak amplitude, kurtosis). Vector is z-score normalized against frozen baseline parameters (`training_stats.npy`) and clipped to $[-10\sigma, +10\sigma]$. |
| **5** | **Supervised Dataset Generation & Stratified Split** | `training/generate_dataset.py` generates labeled windows across normal operations (117 windows), single-fault thermal drift (87 windows), and multi-fault combined compressor failure (87 windows). Partitioned into an 80/20 stratified train/validation split (`split.npz`). |
| **6** | **Edge Deep Learning Model Architecture & Training** | `training/train_model.py` constructs a compact Multi-Layer Perceptron (Input 6 $\rightarrow$ Dense 32 ReLU $\rightarrow$ Dense 16 ReLU $\rightarrow$ Dense 3 Softmax). Trains with Adam optimizer and sparse categorical cross-entropy, achieving 100.0% validation accuracy and 100.0% recall on Class 2 (Critical) breaches (> 88% quality gate). |
| **7** | **Quantization & Structured Neuron Pruning** | `training/convert_ptq.py` executes full integer post-training quantization (PTQ INT8) using 234 calibration samples. `training/prune_quantise.py` executes structured neuron pruning with a PolynomialDecay schedule, removing 35.4% of hidden layer units (32/16 $\rightarrow$ 21/10) to create M3 Pruned INT8. |
| **8** | **Containerized Microservice Packaging** | `inference/Dockerfile` packages dependencies on `python:3.11-slim` with distinct Docker cache layers. Dependency installation occurs prior to copying application logic and model artifacts, enabling sub-second incremental builds. Dynamic model loading is configured via `MODEL_PATH`. |
| **9** | **Automated Edge Orchestration & Idempotent Deployment** | `deployment/logibridge_deploy.yml` utilizes Ansible to bind-mount host directory `/opt/logibridge`, copy model weights and drift references, pull updated images, and verify container health. Successive executions verify complete idempotency (`changed=0`). |
| **10** | **Autonomous Drift Detection & Store-and-Forward Bridging** | `monitoring/drift_monitor.py` tracks Population Stability Index (PSI) on $P(\text{Normal})$ over a rolling 100-window buffer. Shifts exceeding $\text{PSI} > 0.25$ trigger automated alert dispatch. Local MQTT bridge queues alerts with QoS 1 disk persistence during cellular outages, syncing immediately upon link reconnection. |

---

## Section 3 – Over-The-Air (OTA) Fleet Update Strategy (Components D2, E3)

### Fleet Fleet Assumptions
- Model Artifact Size ($m$): $3.63\text{ KB} \approx 0.0036\text{ MB}$ (INT8 Pruned)
- Base Container Image Size ($S$): $149.2\text{ MB}$ (`python:3.11-slim` + runtime libraries)
- Cellular Data Tariff: ₹0.10 per MB
- Pilot Fleet Size: 85 refrigerated trucks
- Commercial Fleet Size: 265 refrigerated trucks
- Retraining & Deployment Cadence: Every 6 weeks (~8.7 update cycles per year)

### Quantitative Strategy Comparison

| Strategy | Fleet Payload per Cycle | Cellular Cost per Cycle | Annual Fleet Cost (Pilot / 85 Trucks) | Blast Radius Risk | Operational Complexity |
|---|---|---|---|---|---|
| **Full Immediate Push** (All 85 at once) | $85 \times 0.0036\text{ MB} = 0.31\text{ MB}$ | ₹0.031 | ₹0.27 / year | **CRITICAL (100% of fleet exposed to regression)** | Low |
| **Canary Deployment** (10 trucks, then 75) | $10 \times m \rightarrow 75 \times m = 0.31\text{ MB}$ (+0.036 MB rollback) | ₹0.031 – ₹0.035 | ₹0.27 – ₹0.30 / year | **LOW (Strictly gated at 11.7% of fleet)** | Moderate (Automated via Ansible tags) |
| **Shadow Deployment** (Parallel inference for 14 days) | $0.31\text{ MB} + 85 \times 2.42\text{ MB} = 206.0\text{ MB}$ | ₹20.60 | ₹179.22 / year | **ZERO (New predictions quarantined)** | High (Requires dual-runtime container and high cellular uplink) |

### Engineering Decision & Justification: Canary Strategy

We select the **Canary Deployment Strategy** (10 pilot vehicles on metropolitan corridors with stable 4G connectivity, evaluated over 72 operating hours prior to general rollout to the remaining 75 trucks).

1. **Safety & Blast Radius:** In cold-chain logistics, an undetected model bug (such as an inverted temperature sign or false-negative suppression) risks catastrophic cargo loss (e.g., the ₹28 lakh biologics loss cited in project requirements). A full immediate rollout risks 100% of vehicles simultaneously. Canary deployment restricts exposure to 10 vehicles carrying non-critical cargo on monitored urban routes.
2. **Connectivity Constraints on Shadow Mode:** While shadow mode prevents regressions by running the candidate model alongside the production model in parallel, uploading shadow predictions for cloud evaluation generates over 206 MB of uplink traffic. On highway routes with 35–90 minute cellular blackouts, shadow predictions cannot reach cloud validators in time, rendering offline shadow comparison ineffective.
3. **Automated Rollback Criteria:** The canary cohort is monitored continuously. If Population Stability Index exceeds $\text{PSI} > 0.25$ or Class-2 (Critical) recall drops below 98%, the Ansible playbook automatically rolls back `/opt/logibridge/model.tflite` to the previous stable checkpoint within 15 seconds.

### Docker Layer-Cache & Bandwidth Economics
- **Full Image Pull:** $85 \times 149.2\text{ MB} = 12,682\text{ MB} = 12.68\text{ GB} \approx ₹1,268.20\text{ per cycle}$ (₹11,033/year).
- **Layer-Cached Model Push:** Changing only `COPY model.tflite .` leverages cached base OS and pip layers (`CACHED`), pushing only $85 \times 0.0036\text{ MB} = 0.31\text{ MB} \approx ₹0.031\text{ per cycle}$ (**₹1,268 saved per cycle**).
- **LogiEdge Bind-Mount Deployment:** The production Ansible playbook mounts `/opt/logibridge:/models`. A model update writes only the 3.63 KB `.tflite` file into the host directory and triggers a container restart—**reducing network consumption to zero image pulls**.

---

## Section 4 – Empirical Optimization Benchmark (Measured Host Performance)

*Execution parameters: 200 inference iterations following 10 warm-up cycles; evaluated on validation split (57 windows); process energy derived from rated TDP ($P = 65\text{ W} \times \frac{\text{CPU}\%}{\text{Cores}}$).*

| Model Variant | File Size (KB) | Mean Latency (ms) | 95th Percentile Latency (ms) | Validation Accuracy (%) | Class-2 (Critical) Recall (%) | Energy per Inference (mJ) | CPU Package Utilization (%) | Pareto Optimal? |
|---|---|---|---|---|---|---|---|---|
| **M1 – FP32 Baseline** | **5.21** | **0.0213** | **0.0284** | 100.00% | 100.00% | **0.1706** | 12.30% | **YES** |
| **M2 – PTQ Full INT8** | **4.52** | **0.0553** | **0.0849** | 100.00% | 100.00% | **0.4494** | 12.50% | NO |
| **M3 – Pruned + INT8** | **3.63** | **0.0433** | **0.0618** | 100.00% | 100.00% | **0.3409** | 12.12% | **YES** |

### Pareto Frontier & Deployment Recommendation
- **M1 FP32** achieves the lowest execution latency on general x86/ARM host architectures because micro-models (~200 parameters) executed in software interpreters incur quantization/dequantization scaling overhead that outweighs integer SIMD acceleration.
- **M3 Pruned INT8** dominates M2 across all metrics (19.7% smaller memory footprint, 21.7% faster latency, 24.1% lower energy draw) due to the complete removal of 35.4% of dead neurons.
- **Production Recommendation:** We deploy **M3 Pruned INT8** (`m3_pruned_int8.tflite`). Although M1 is slightly faster in microsecond terms, both variants achieve sub-0.1 ms latency (over 100,000× faster than the 40 s budget). M3 delivers the lowest storage footprint (3.63 KB) and provides native hardware compatibility for zero-overhead execution on edge microcontrollers and dedicated NPU accelerators (Hailo-8L).

---

## Section 5 – Continuous Population Stability Index (PSI) Drift Test

Evaluated using `monitoring/drift_monitor.py` tracking $P(\text{Normal})$ distribution across four bins ($[0.0, 0.25, 0.50, 0.75, 1.0]$) relative to clean baseline distribution `[0.0, 0.0, 0.0, 1.0]`:

$$\text{PSI} = \sum_{b=1}^{4} \left(C_b - R_b\right) \times \ln\left(\frac{C_b}{R_b}\right)$$

| Phase of Evaluation | Operational Condition | Observed Distribution $[b_1, b_2, b_3, b_4]$ | Calculated PSI | Operational System Status |
|---|---|---|---|---|
| **Baseline Normal** | Steady-state 4.0 °C, healthy compressor | `[0.00, 0.00, 0.00, 1.00]` | **0.000** | Stable Normal ($< 0.10$) |
| **Early Fault Onset** | Thermal drift starts (+0.08 °C/s) | `[0.07, 0.00, 0.00, 0.93]` | **0.684** | **`[LOGIBRIDGE DRIFT ALERT]`** ($\text{PSI} > 0.25$) |
| **Peak Combined Fault**| Runaway temperature + 1.2 g compressor vibration | `[0.96, 0.00, 0.00, 0.04]` | **2.685** | Critical Excursion ($> 0.25$, Retraining Trigger) |
| **Post-Repair Recovery** | Return to clean refrigerated cycle | `[0.02, 0.00, 0.00, 0.98]` $\rightarrow$ `[0.0, 0.0, 0.0, 1.0]` | **0.000** | System Restored ($< 0.10$) |

---

## Section 6 – Real Technical Difficulties Encountered & Solutions

1. **Rank-1 Block Mask Squeezing in `tfmot`:** When applying structured neuron pruning via TensorFlow Model Optimization (`tfmot`), standard block pruning with blocks spanning a full kernel column (`block_size=(input_dim, 1)`) raised runtime exceptions inside `_maybe_update_block_mask` because pooled 2D masks were collapsed into 1D rank tensors. To resolve this, we engineered an autonomous Keras callback (`NeuronPruning`) that evaluates kernel column $L_2$-norms against a custom `PolynomialDecay` schedule and directly zeroes neuron weights and biases. Following training, dead units are physically excised, producing a genuinely dense architecture (32/16 $\rightarrow$ 21/10) rather than relying on masked sparsity.
2. **Cross-Version Protobuf Gencode Incompatibilities:** In the deployment environment, loading `tf_keras` triggered a fatal `google.protobuf.runtime_version.VersionError` due to gencode version mismatches between installed protobuf runtime libraries. Rather than introducing brittle system-level protobuf downgrades, we encapsulated the mathematical polynomial decay schedule into an autonomous fallback class that operates deterministically without external C-extensions.
3. **Drift Metric Masking via Max-Softmax Confidence:** Initial drift monitoring implementations evaluated maximum softmax probability ($\max_{c} P(c)$). However, when severe thermal or vibration anomalies were injected, the model predicted the `Critical` class with high confidence ($P(\text{Critical}) > 0.99$). Consequently, maximum confidence remained near 1.0, completely masking the operational shift. We corrected this by explicitly monitoring $P(\text{Normal})$. Under anomalous conditions, $P(\text{Normal})$ collapses towards zero, enabling the 4-bin PSI formulation to immediately spike from 0.000 to > 0.68 within six evaluation windows.
