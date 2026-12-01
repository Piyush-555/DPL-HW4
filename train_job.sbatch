#!/bin/bash
#SBATCH --job-name=trn
#SBATCH --partition=1day
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Load required modules (the course cluster: NVIDIA GPUs, CUDA). numpy comes with PyTorch; read the WAV files with
# Python's built-in `wave` module (or install scipy with `pip install --user scipy`)
ml PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
ml tqdm/4.66.5-GCCcore-13.3.0   # must be built with the same GCCcore (13.3.0) as PyTorch

# Run from the directory you submitted from (num_workers in the config <= --cpus-per-task)
python train.py
