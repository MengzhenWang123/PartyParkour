#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
project="$PWD"
: "${PHP_PARTYMIMIC_ROBOT_XML:?set the path to the G1 PHP XML}"
: "${PHP_ROOT:?set PHP_ROOT to the PHP checkout}"
export PYTHONPATH="$project:$project/runtime:$PHP_ROOT:$PHP_ROOT/thirdparty/holosoma/src/holosoma:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PHP_LAYOUT_DIR="${PHP_LAYOUT_DIR:-$project/layouts_no94}"
export PM_ISAAC_CHECK=0
case "$1" in
  prepare) exec "${PM_PYTHON:-python3}" -u prepare_party.py ;;
  export) exec "${PM_PYTHON:-python3}" -u export_actor.py "$2" "$3" ;;
  rays) exec "${PM_PYTHON:-python3}" -u check_rays.py ;;
  joints) exec "${PM_PYTHON:-python3}" -u check_joint_frames.py ;;
  physical-rays) exec "${PM_PYTHON:-python3}" -u verify_physical_height.py ;;
  smoke) export TORCH_COMPILE_DISABLE=1; steps=2; n=16; options=(--wm_batch 16 --pi_batch 16 --horizon 4 --warmup_steps 20 --wm_batches 1 --critic_epochs 1 --critic_minibatches 1 --buffer_steps 32 --ckpt_every 2 --log_every 1);;
  train) steps=${PHP_TOTAL_UPDATES:-20000}; n=${PM_TRAIN_ENVS:-4096}; options=(--buffer_steps 384 --ckpt_every 1000 --log_every "${PHP_LOG_EVERY:-20}");;
  *) exit 64;;
esac
export PM_LOG_DIR="${PM_LOG_DIR:?specify new run directory}"
if [[ -e "$PM_LOG_DIR/train_log.csv" && -z "${PHP_RESUME:-}" ]]; then echo 'Select a new directory for cold start' >&2; exit 65; fi
if [[ -n "${PHP_RESUME:-}" ]]; then options+=(--resume "$PHP_RESUME"); fi
if [[ -n "${PHP_FOCUS_INIT:-}" ]]; then options+=(--focus-init "$PHP_FOCUS_INIT"); fi
if [[ -n "${PHP_FOCUS_POLICY:-}" ]]; then options+=(--focus-policy "$PHP_FOCUS_POLICY"); fi
exec "${PM_PYTHON:-python3}" -u train_isaac.py --robot g1php --terrain --actor-scan --pipeline --seed 37 --lr .0001 --pi_lr_mult 1 \
    --motion_dir "$PHP_LAYOUT_DIR/party_clips" --num_envs "$n" --iterations "$steps" --wm_mirror 0 --act_lag 0,0 \
    --wrist_payload 0 --dr_solref '' --dr_armature '' --dr_damping '' --dr_torsion '' --log_dir "$PM_LOG_DIR" "${options[@]}"

