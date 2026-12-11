#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on a Colab runtime with a compatible NVIDIA GPU.
if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc is unavailable; enable a Colab GPU runtime."
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi is unavailable; GPU metadata cannot be recorded."
  exit 1
fi

mkdir -p resultados/auditoria/cuda resultados/auditoria/benchmarks
stamp=$(date +%Y%m%d_%H%M%S)
log="resultados/auditoria/cuda/colab_campaign_${stamp}.log"
exec > >(tee -a "$log") 2>&1

echo "campaign_start=$(date --iso-8601=seconds)"
echo "host=$(hostname)"
echo "nvcc_path=$(command -v nvcc)"
nvcc --version
nvidia-smi

for block in 64 128 256; do
  echo
  echo "========== CUDA BLOCK_SIZE=${block} =========="
  make clean
  make all BLOCK_SIZE="$block"
  make test BLOCK_SIZE="$block"
  ./validar_cuda 20000 10 0.5
  ./benchmark_cuda 2000 10 0.5 15
  ./benchmark_cuda 5000 10 0.5 15
  ./benchmark_cuda 10000 10 0.5 15
  ./benchmark_cuda 20000 10 0.5 15
done

echo
echo "========== COMPUTE SANITIZER MEMCHECK =========="
if command -v compute-sanitizer >/dev/null 2>&1; then
  for tool in memcheck racecheck initcheck synccheck; do
    echo "--- Compute Sanitizer: ${tool} ---"
    compute-sanitizer --error-exitcode 99 --tool "$tool" ./validar_cuda 20000 10 0.5
  done
else
  echo "WARNING: compute-sanitizer unavailable; Memcheck/Racecheck/Initcheck/Synccheck not run."
fi

echo "campaign_end=$(date --iso-8601=seconds)"
echo "campaign_log=${log}"
echo "CSV: resultados/auditoria/benchmarks/benchmark_resultados_estadisticos.csv"
