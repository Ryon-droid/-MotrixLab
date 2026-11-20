#!/usr/bin/env bash
# Use the week-6 source tree even though week5's editable install is in .venv.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/source/motrix_envs/src:$ROOT/source/motrix_env_core/src:$ROOT/source/motrix_env_motrixsim/src:$ROOT/source/motrix_env_mujoco/src:$ROOT/source/motrix_robots/src:$ROOT/source/motrix_rl/src:$ROOT/source/motrix_rl_rslrl/src:$ROOT/source/motrix_rl_skrl/src:$ROOT/source/motrix_rl_builtin/src:$ROOT/source/motrix_deploy/src:$ROOT/source/motrix_deploy_tasks/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
