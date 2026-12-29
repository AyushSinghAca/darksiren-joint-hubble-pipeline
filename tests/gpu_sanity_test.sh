#!/bin/bash
# GPU regression test: run from the repo's top folder with   sbatch tests/gpu_sanity_test.sh
# Loads the pipeline for GW150914, evaluates prior + likelihood once at the reference
# point (H0=70) and compares with the values from the known-good version (Dec 2026).
#SBATCH --job-name=gpu_sanity_test
#SBATCH --partition=gpu-a100-40
#SBATCH --qos=low
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/gpu_sanity_test_%j.out
# conda: set CONDA_SH (e.g. in ~/.bashrc) if your conda.sh is not in ~/miniforge3
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate dsgw
# Do NOT load the cluster CUDA module
module unload cuda/12.3 2>/dev/null

export CHIMERA_ENABLE_GPU=true
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cublas/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cusparse/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cusolver/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cufft/lib:\
$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH

# JAX preallocates ~90% of GPU memory by default, which can starve cuFFT's
# own scratch-buffer allocation when it tries to build a large batched FFT
# plan (seen as "Failed to create cuFFT batched plan with scratch
# allocator" / RET_CHECK fft_plan != nullptr). Capping JAX's preallocated
# fraction leaves it headroom. If .90 doesn't fully resolve it, try .50;
# if the issue persists even then, switch to the more aggressive
# alternative commented out below instead.
export XLA_PYTHON_CLIENT_MEM_FRACTION=.90
# export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CHIMERA_ENABLE_GPU=true
export EVENT_NAME=GW150914
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/pipeline:$PWD/data_prep"
python -c "
exec(open('pipeline/joint_pipeline_full.py').read())
x = sanity_check()
lp, ll = float(joint_log_prior(x)), float(joint_loglikelihood(x))
REF_LP, REF_LL = -47.878231834190814, -9.584193515870872
ok = abs(lp - REF_LP) < 1e-6 and abs(ll - REF_LL) < 1e-6
print(f'log_prior  {lp!r}  expected {REF_LP!r}')
print(f'joint logL {ll!r}  expected {REF_LL!r}')
print('RESULT: PASS -- same numbers as the known-good version' if ok else 'RESULT: FAIL -- numbers changed')
"
