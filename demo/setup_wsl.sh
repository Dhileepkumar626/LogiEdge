#!/bin/bash
# One-time WSL Ubuntu setup for the local demo. Asks for your sudo password once.
# The demo runs from ~/logiedge, a copy, so it can't overwrite the submitted results or inference/model.tflite.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)

sudo apt-get update -q
sudo apt-get install -y -q mosquitto mosquitto-clients docker.io docker-buildx ansible python3-docker pipx
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker mosquitto

# Ubuntu bundles 3.7, which has no docker_image_pull; 5.x needs a newer ansible-core than Ubuntu's
ansible-galaxy collection install 'community.docker:>=3.8.0,<5.0.0'
pipx install uv

mkdir -p ~/logiedge
cp -r "$REPO"/. ~/logiedge/
# requirements.txt needs Python 3.11; Ubuntu 24.04 ships 3.12
~/.local/bin/uv venv --python 3.11 --allow-existing ~/logiedge/.venv
~/.local/bin/uv pip install --python ~/logiedge/.venv/bin/python -r ~/logiedge/requirements.txt

echo "SETUP DONE"
