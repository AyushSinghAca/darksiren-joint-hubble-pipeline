#!/bin/bash
# One event: pipeline setup -> nested sampling -> saved posterior.
# Submit from the repo's top folder:
#   sbatch --export=ALL,EVENT_NAME=GW150914,OUTPUT_DIR=results_final slurm/submit_pipeline.sh
#SBATCH --job-name=trace_usage
#SBATCH --partition=gpu-a100-40
#SBATCH --qos=low
#SBATCH --output=logs/trace_usage_%j.out
#SBATCH --error=logs/trace_usage_%j.err
#SBATCH --time=5:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1

mkdir -p logs

# conda: set CONDA_SH (e.g. in ~/.bashrc) if your conda.sh is not in ~/miniforge3
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate dsgw

# use the CUDA libraries installed in the dsgw environment, not the cluster module
module unload cuda/12.3 2>/dev/null

# without this, importing CHIMERA puts all JAX work on the CPU
export CHIMERA_ENABLE_GPU=true
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cublas/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cusparse/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cusolver/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cufft/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH

# leave GPU memory free for cuFFT (a "Failed to make cuFFT batched plan" message in the .err log is harmless)
export XLA_PYTHON_CLIENT_MEM_FRACTION=.90

python -c "import jax; print(jax.devices())"

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/pipeline:$PWD/data_prep${PYTHONPATH:+:$PYTHONPATH}"
python tests/trace_usage.py
