#!/bin/bash
set -e
source /home/ubuntu/anaconda3/etc/profile.d/conda.sh
conda activate qwen3
cd ~/github/"SFT+RL Qwen3 for GSM8K"
export HF_ENDPOINT=https://hf-mirror.com

# Wait for model download to complete
echo "Waiting for Qwen3-1.7B-Base download..."
while [ ! -f ./models/Qwen3-1.7B-Base/model.safetensors ]; do
    sleep 10
done
echo "Model download complete!"

# Run both baseline evaluations
echo "Starting baseline evaluations..."
python src/eval_base_gsm8k.py

echo "All done!"
