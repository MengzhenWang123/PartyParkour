#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
: "${PHP_ROOT:?set PHP_ROOT to the PHP checkout}"
: "${CUDA_VISIBLE_DEVICES:?select the assigned GPU devices}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$PWD:$PWD/runtime:$PHP_ROOT:$PHP_ROOT/thirdparty/holosoma/src/holosoma:$PHP_ROOT/motion_matching:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHP_KIT_ARGS="${PHP_KIT_ARGS:---portable-root $PWD/.cache/kit --/plugins/carb.tasking.plugin/threadCount=4 --/plugins/omni.tbb.globalcontrol/maxThreadCount=4 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1}"
mkdir -p "$PWD/.cache/kit"
exec "${ISAAC_PYTHON:-python3}" -u "$PWD/$1" "${@:2}"
