#!/bin/bash
# ============================================================
# Server setup script for DATA3888 Hierarchical Cell Classifier
# Environment: PyTorch + CUDA 12.8
# ============================================================

set -e

echo "=== Step 1: Install PyTorch with CUDA 12.8 ==="
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "=== Step 2: Install other dependencies ==="
pip install -r requirements.txt

echo "=== Step 3: Create required directories ==="
mkdir -p saved_models/stagewise results/cams results/plots Data

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Usage examples:"
echo "  # End-to-end training with ViT (recommended):"
echo "  python run_train.py --model vit --type 1 --epochs 30 --batch-size 32 --checkpoint-dir saved_models/vit_run1"
echo ""
echo "  # End-to-end training with ResNet18:"
echo "  python run_train.py --model resnet --type 1 --epochs 30 --batch-size 64 --checkpoint-dir saved_models/resnet_run1"
echo ""
echo "  # Stagewise training:"
echo "  python run_train.py --model resnet --type 0"
echo ""
echo "NOTE: Make sure your Data/ folder is in the project root before training."
echo "      You can upload data separately with: scp -r ./Data user@server:~/project/"
