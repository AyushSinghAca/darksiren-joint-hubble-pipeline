# Installing the `dsgw` environment

Tested on Tursa (A100, CUDA 12 via pip wheels), Python 3.11. Do this on a **login node**
(needs internet).

```bash
# 1. conda: install Miniforge (github.com/conda-forge/miniforge) into ~/miniforge3
#    (elsewhere? then put  export CONDA_SH=<conda>/etc/profile.d/conda.sh  in ~/.bashrc)
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"

# 2. new env
conda create -n dsgw python=3.11 -y
conda activate dsgw

# 3. packages, exact versions and commits
pip install -r env/requirements.txt

# 4. check
JAX_PLATFORMS=cpu python -c "import jax, jimgw, blackjax, CHIMERA, anesthetic; print(jax.__version__, hasattr(blackjax, 'nss'))"
#   expect: 0.10.2 True
```

Then `sbatch tests/gpu_sanity_test.sh` must print `RESULT: PASS`.

## Pinned packages that need care

| Package | Source | Why it matters |
|---|---|---|
| jim (`jimgw`) | GW-JAX-Team/jim @ `49fa075a8bfa870d5f525a535e9ac6c267b4ad87` (branch `injections_blackjax`) | the branch is no longer listed on GitHub, but the commit downloads by full hash. **No PyPI release** has `HeterodynedPhaseMarginalizedLikelihoodFD` — don't `pip install jimGW`. |
| blackjax | handley-lab/blackjax @ `97a6f7f8ece17543598ed224e432ae1cd9b5c3fe` (tag v0.1.0-beta, branch `nested_sampling`) | provides `blackjax.nss`; upstream blackjax does not |
| ripple (`ripplegw`) | GW-JAX-Team/ripple @ `aff5ec8bd158c952c10812b4c188e28afaf7f27e` | waveform used by jim |
| flowMC | GW-JAX-Team/flowMC @ `3da8d75e7b6b30beb41e8190b407756f31627c47` | jim dependency |
| CHIMERA | `chimera-gw==2.0.0` (PyPI) | population, cosmology, selection function |
| jax | 0.10.2 + `jax-cuda12-plugin` / `pjrt` 0.10.2 | GPU |

All four pinned commits were checked to download from GitHub (28 Dec 2026).

## Other files here

- `requirements.txt` — what to install (above).
- `requirements.txt` pins every package exactly; it is all you need. (Full pip/conda snapshots
  of the Dec 2026 environment were removed as not reusable outside Tursa.)

## GPU runtime settings (already in `slurm/submit_pipeline.sh`)

`module unload cuda/12.3`; `LD_LIBRARY_PATH` pointing at the pip NVIDIA libraries
(cublas, cusparse, cusolver, cudnn, cufft, cuda_runtime); `CHIMERA_ENABLE_GPU=true`
(essential, KNOWN_ISSUES 12); `XLA_PYTHON_CLIENT_MEM_FRACTION=.90`.
