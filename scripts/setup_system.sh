#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
git submodule update --init --recursive

sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build \
  liboctomap-dev libfcl-dev libgl1 libgl1-mesa-dev
