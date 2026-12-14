
#!/bin/bash
#SBATCH --job-name=distilbert_train
#SBATCH --account=2026-fall-ds-677-ikoutis-sre25
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/wulver/logs/train_%j.out
#SBATCH --error=experiments/wulver/logs/train_%j.err

set -euo pipefail

# Navigate to the project directory
cd "$SLURM_SUBMIT_DIR"

echo "========================================"
echo "DUAL-HEAD DISTILBERT TRAINING"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo "Git commit: $(git rev-parse HEAD)"
echo "========================================"

# Load the Conda environment
module load Miniforge3/24.11.3-0

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate distilbert-project

# Environment configuration
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Verify Python and GPU availability
echo "Python environment:"
which python
python --version

echo "GPU information:"
nvidia-smi

python - <<'PY'
import torch
import transformers
import datasets
import sklearn

print("PyTorch:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)
print("Scikit-learn:", sklearn.__version__)
print("CUDA available:", torch.cuda.is_available())

assert torch.cuda.is_available(), "CUDA GPU is not available."

print("GPU:", torch.cuda.get_device_name(0))
print(
    "GPU memory (GB):",
    round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
)
PY

# Verify that the processed dataset exists
for file in train.csv validation.csv test.csv label_mappings.json
do
    if [ ! -f "data/processed/$file" ]; then
        echo "Missing dataset file: $file"
        exit 1
    fi
done

# Run the full training experiment
echo "Starting DistilBERT training..."

python -u src/train.py \
    --epochs 3 \
    --batch-size 16 \
    --learning-rate 2e-5 \
    --max-length 128 \
    --dropout 0.1 \
    --seed 42

echo "========================================"
echo "TRAINING COMPLETED SUCCESSFULLY"
echo "End time: $(date)"
echo "========================================"
