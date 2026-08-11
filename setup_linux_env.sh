#!/bin/bash

# Setup script for the SITL Linux environment (Ubuntu/Debian)
# This will install gym-pybullet-drones and compile pycffirmware for Crazyflie SITL.

set -e

echo "=== Drone Simulation Linux Environment Setup ==="

# 1. Check for system dependencies needed for pycffirmware and simulation
echo "[1/4] Checking system dependencies..."
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-dev build-essential swig git libgl1 libosmesa6-dev

# 2. Create and activate virtual environment
echo "[2/4] Setting up Python virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate

# 3. Install Python requirements
echo "[3/4] Installing Python dependencies..."
pip install --upgrade pip
pip install -r src/requirements_sim.txt
if [ ! -d "third_party/gym-pybullet-drones" ]; then
    mkdir -p third_party
    cd third_party
    git clone https://github.com/utiasDSL/gym-pybullet-drones.git
    cd gym-pybullet-drones
    pip install -e .
    cd ../..
else
    echo "gym-pybullet-drones already exists in third_party/. Skipping clone."
fi
pip install -e .

# 4. Clone and compile pycffirmware
echo "[4/4] Setting up pycffirmware..."
if [ ! -d "third_party/pycffirmware" ]; then
    mkdir -p third_party
    cd third_party
    git clone --recursive https://github.com/utiasDSL/pycffirmware.git
    cd pycffirmware/wrapper
    bash build_linux.sh
    cd ../../..
else
    echo "pycffirmware already exists in third_party/. Skipping clone."
fi

# Ensure pycffirmware is in PYTHONPATH
# This will be sourced by the user before running experiments.
echo ""
echo "=== Setup Complete! ==="
echo "To run experiments, ensure you activate the environment and set PYTHONPATH:"
echo "source .venv/bin/activate"
echo "export PYTHONPATH=\$PYTHONPATH:\$(pwd)/third_party/pycffirmware"
