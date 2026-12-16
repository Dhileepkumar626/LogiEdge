#!/bin/bash
# Silent, captioned demo: everything runs live and each step explains itself on screen.
# Start it from a full-screen Windows Terminal, then record:
#   wsl -d Ubuntu-24.04 -- bash ~/logiedge/demo/run_demo.sh         all scenes
#   wsl -d Ubuntu-24.04 -- bash ~/logiedge/demo/run_demo.sh 5 6     retake some scenes
# Scene 7 asks for your sudo password once. Scene 8 needs the image scene 5 pushes.
cd ~/logiedge || exit 1
if [ -z "${TMUX:-}" ]; then
  tmux kill-session -t demo 2>/dev/null
  exec tmux -u new-session -s demo "bash demo/run_demo.sh $*"
fi

export TF_CPP_MIN_LOG_LEVEL=3 PYTHONUNBUFFERED=1
PY=.venv/bin/python
IMAGE=localhost:5000/logibridge-inference:latest
TIMING=/tmp/logiedge_timing.log
: > "$TIMING"

tmux set -g status off
tmux set -g remain-on-exit on
tmux set -g pane-border-status top
tmux set -g pane-border-format ' #{pane_title} '
tmux select-pane -T 'DEMO'
P_INFER=$(tmux split-window -h -l 45% -d -P -F '#{pane_id}' 'sleep infinity')
P_DRIFT=$(tmux split-window -v -t "$P_INFER" -d -P -F '#{pane_id}' 'sleep infinity')
P_MQTT=$(tmux split-window -v -t "$P_DRIFT" -d -P -F '#{pane_id}' 'sleep infinity')
tmux select-pane -t "$P_INFER" -T 'INFERENCE SERVICE'
tmux select-pane -t "$P_DRIFT" -T 'PSI DRIFT MONITOR'
tmux select-pane -t "$P_MQTT" -T 'MQTT: mosquitto_sub logibridge/#'

in_pane() { tmux respawn-pane -k -t "$1" "$2"; }
start_inference() { in_pane "$P_INFER" "$PY inference/inference_service.py"; }
stop_inference() { in_pane "$P_INFER" "echo 'stopped: the deployed container takes over'; sleep infinity"; }
start_drift() { in_pane "$P_DRIFT" "$PY monitoring/drift_monitor.py"; }
start_mqtt() { in_pane "$P_MQTT" "mosquitto_sub -t 'logibridge/#' -v | stdbuf -oL cut -c1-80"; }
sim() { $PY data_pipeline/simulator.py "$@"; }

say() {
  printf '\n\033[1;30;43m %s \033[0m\n' "$1"; shift
  for line in "$@"; do printf '\033[1;33m %s\033[0m\n' "$line"; done
  sleep 6
}
scene() { clear; printf '\033[1;37;44m SCENE %s \033[0m\n' "$1"; }
show_image() { explorer.exe "$(wslpath -w "$1")"; read -rp 'Close the image, then press Enter: '; }

scene1() {
  scene '1 of 8: LogiEdge, cold-chain edge AI for FreightBridge'
  say 'Repository and team' 'Sensor simulator -> local MQTT -> preprocessing -> TFLite -> alerts, on each truck.'
  ls
  awk -F'|' '/2025AE/ {print $3 $4 " " $2}' README.md
  sleep 8
  say 'System architecture diagram'
  show_image scenario_architecture/system_architecture.png
}

scene2() {
  scene '2 of 8: dataset, training and model conversion, run live'
  say 'Dataset: Normal, Warning and Critical windows from the simulator'
  $PY training/generate_dataset.py
  say 'M1: train the FP32 MLP. Accuracy must exceed 88%.' 'Includes the mandatory experiment with stats shifted by 3 sigma.'
  $PY training/train_model.py 2>&1 | tail -15
  sleep 6
  say 'M2: full INT8 post-training quantisation'
  $PY training/convert_ptq.py 2>&1 | tail -4
  say 'M3: 35% neuron pruning (32/16 -> 21/10), then INT8'
  $PY training/prune_quantise.py 2>&1 | tail -6
  say 'Reference distribution for PSI: 300 clean windows'
  $PY monitoring/drift_monitor.py --build-reference
  ls -l training/models/*.tflite
  sleep 6
}

scene3() {
  scene '3 of 8: benchmark and Pareto analysis'
  say 'Five metrics, 200 runs after 10 warm-ups, 65 W desktop TDP' 'Measured live in WSL. The report uses the mean of 3 runs on Windows, so values differ slightly.'
  $PY optimisation/benchmark.py --tdp 65 2>&1 | tail -6
  column -ts, optimisation/results/benchmark_results.csv | cut -c1-110
  sleep 8
  say 'Pareto chart'
  show_image optimisation/results/pareto_chart.png
  say 'Recommendation: deploy M2 (INT8) to the 85 trucks' \
    'Latency: about 40 s budget inside the 90 s SLA, measured under 0.1 ms.' \
    'Memory: about 3 KB model on a Raspberry Pi 5 with 8 GB RAM.' \
    'Critical recall: above the 95% requirement.' \
    'M2 and M3 differ only by run-to-run noise. M2 needs no pruning step.'
  sleep 8
}

scene4() {
  scene '4 of 8: live pipeline at real speed'
  say 'Starting the inference service and MQTT subscriber'
  : > inference/alerts.jsonl
  start_inference; start_mqtt
  sleep 8
  say 'Normal operation: --anomaly none'
  sim --anomaly none --duration 50
  say 'Refrigeration fault: --anomaly temp_drift' 'Temperature climbs and alerts appear on the right.'
  sim --anomaly temp_drift --duration 60
  say 'Compressor and temperature fault: --anomaly combined'
  sim --anomaly combined --duration 45
  say 'Alerts in the local log, alerts.jsonl'
  wc -l inference/alerts.jsonl
  tail -3 inference/alerts.jsonl | cut -c1-100
  sleep 8
}

scene5() {
  scene '5 of 8: Docker build and OTA layer cache'
  say 'Full image build: dependencies first, model last'
  docker start registry >/dev/null 2>&1 || docker run -d -p 5000:5000 --name registry registry:2 >/dev/null
  docker rmi "$IMAGE" >/dev/null 2>&1
  docker builder prune -af >/dev/null 2>&1
  docker build --progress=plain --build-context pipeline=data_pipeline -t "$IMAGE" inference 2>&1 | grep -E '^#[0-9]+ (\[|DONE|CACHED)' | cut -c1-90
  sleep 5
  say 'OTA update: replace only the model file (M2 -> M3) and rebuild' 'Only the COPY model.tflite step should run. Everything before it is CACHED.'
  cp training/models/m3_pruned_int8.tflite inference/model.tflite
  docker build --progress=plain --build-context pipeline=data_pipeline -t "$IMAGE" inference 2>&1 | grep -E '^#[0-9]+ (\[|DONE|CACHED)' | cut -c1-90
  sleep 8
  docker history "$IMAGE" | head -8 | cut -c1-100
  sleep 6
  local image_bytes model_bytes
  image_bytes=$(docker image inspect -f '{{.Size}}' "$IMAGE")
  model_bytes=$(stat -c %s inference/model.tflite)
  say 'Bandwidth saving for 85 trucks, at Rs 0.10 per MB'
  awk -v s="$image_bytes" -v m="$model_bytes" 'BEGIN {
    S = s / 1e6; M = m / 1e6; full = 85 * S; layer = 85 * M
    printf "  Full image: 85 x %.1f MB = %.1f MB = Rs %.2f per update\n", S, full, full * 0.10
    printf "  Model layer: 85 x %.4f MB = %.3f MB = Rs %.3f per update\n", M, layer, layer * 0.10
    printf "  Saving: %.1f MB = Rs %.2f per update (%.3f%%)\n", full - layer, (full - layer) * 0.10, (full - layer) / full * 100
  }'
  sleep 15
  say 'Restore the recommended M2 and push to the local registry'
  cp training/models/m2_ptq_int8.tflite inference/model.tflite
  docker build --build-context pipeline=data_pipeline -t "$IMAGE" inference >/dev/null 2>&1
  docker push "$IMAGE" | tail -1 | cut -c1-90
  say 'MODEL_PATH: same image, running M1 FP32 with no rebuild'
  docker run --rm -d --name model-switch --network host -v "$PWD/training/models:/models" \
    -e MODEL_PATH=/models/m1_fp32.tflite -e TRUCK_ID=TRK002 "$IMAGE" >/dev/null
  sleep 3
  sim --truck-id TRK002 --anomaly none --speed 10 --duration 80 >/dev/null
  docker logs model-switch 2>&1 | grep -m1 connected | cut -c1-90
  docker logs model-switch 2>&1 | grep INFER | tail -4 | cut -c1-90
  docker stop -t 1 model-switch >/dev/null
  sleep 8
}

scene6() {
  scene '6 of 8: PSI drift: clean, inject, alert, recover'
  say 'PSI on P(Normal), last 100 inferences, printed every 60 s' 'Watch the PSI DRIFT MONITOR pane.'
  start_inference; start_mqtt
  sleep 6
  say 'Warm-up: the first 30 s windows fill before PSI starts'
  sim --anomaly none --duration 45
  start_drift
  say 'Clean data at real speed'
  sim --anomaly none --duration 110
  say 'Drift injection: --anomaly combined mid-run' 'PSI must pass 0.25 within 5 minutes.'
  sim --anomaly combined --duration 100
  say 'Recovery: clean data restored at 20x' 'Replacing all 100 inferences takes about 17 minutes in real time, so this part runs at --speed 20.'
  sim --anomaly none --speed 20 --duration 1150
  say 'Waiting for the next 60 s PSI print: it must be below 0.10'
  sleep 62
}

scene7() {
  scene '7 of 8: offline operation'
  say 'The network is about to be removed. This step needs sudo.'
  sudo -v
  local gw
  gw=$(ip route show default | awk '{print $3; exit}')
  trap 'sudo ip route add default via "$gw" dev eth0 2>/dev/null' EXIT
  sudo ip route del default
  ping -c 2 -W 1 8.8.8.8
  say 'No network. A fault still reaches the local broker and the local alert log.' 'The ops-centre bridge is not enabled, so no sync is shown here.'
  local before after
  before=$(wc -l < inference/alerts.jsonl)
  sim --anomaly combined --duration 50
  after=$(wc -l < inference/alerts.jsonl)
  printf '  alerts.jsonl: %s -> %s lines while offline\n' "$before" "$after"
  sudo ip route add default via "$gw" dev eth0
  trap - EXIT
  say 'Network restored'
}

scene8() {
  scene '8 of 8: Ansible deployment, run twice'
  say 'Clean edge node: removing the old container and /opt/logibridge'
  stop_inference
  sudo -v
  docker rm -f logibridge-inference >/dev/null 2>&1
  sudo rm -rf /opt/logibridge
  local play="sudo env ANSIBLE_COLLECTIONS_PATH=$HOME/.ansible/collections ansible-playbook -i inventory.ini logibridge_deploy.yml"
  say 'Run 1: the 7 tasks make their changes'
  (cd deployment && $play)
  sleep 8
  say 'Run 2, nothing changed in between: the recap must show changed=0'
  (cd deployment && $play)
  sleep 10
  say 'The deployed container classifies live data'
  docker ps --filter name=logibridge-inference --format '{{.Names}}  {{.Image}}  {{.Status}}'
  sim --anomaly none --duration 40
  docker logs logibridge-inference | tail -3 | cut -c1-90
  sleep 8
}

for n in ${*:-1 2 3 4 5 6 7 8}; do
  "scene$n"
  echo "scene $n done at ${SECONDS}s" >> "$TIMING"
done
clear
cat "$TIMING"
say 'End of demo'
read -rp 'Press Enter to close: '
tmux kill-session -t demo
