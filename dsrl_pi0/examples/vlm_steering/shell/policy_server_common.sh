#!/usr/bin/env bash
# Shared helpers: run Pi0 server in openpi env, client in env_libero.

set -euo pipefail

OPENPI_ENV="${OPENPI_ENV:-${OPENPI_ROOT}/.venv}"
LIBERO_CLIENT_ENV="${LIBERO_CLIENT_ENV:-${OPENPI_ROOT}/env_libero}"
OPENPI_PY="${OPENPI_ENV}/bin/python"
LIBERO_PY="${LIBERO_CLIENT_ENV}/bin/python"

POLICY_SERVER_PID=""
POLICY_SERVER_LOG=""
POLICY_PORT_EFFECTIVE=""

vlm_steering_require_envs() {
  if [[ ! -x "$OPENPI_PY" ]]; then
    echo "Missing openpi python: $OPENPI_PY" >&2
    return 1
  fi
  if [[ ! -x "$LIBERO_PY" ]]; then
    echo "Missing LIBERO client python: $LIBERO_PY" >&2
    return 1
  fi
}

# Returns last matching Hydra override value for key=<value>.
vlm_steering_extract_override() {
  local key="$1"
  shift
  local out=""
  local arg
  for arg in "$@"; do
    if [[ "$arg" == "${key}="* ]]; then
      out="${arg#*=}"
    fi
  done
  printf '%s' "$out"
}

vlm_steering_wait_for_port() {
  local host="$1"
  local port="$2"
  local timeout_s="${3:-600}"
  "$OPENPI_PY" -c "import socket,time,sys;h='$host';p=int('$port');t=time.time()+int('$timeout_s')
while time.time()<t:
  s=socket.socket();s.settimeout(0.5)
  try:
    s.connect((h,p));s.close();sys.exit(0)
  except Exception:
    s.close();time.sleep(0.25)
sys.exit(1)"
}

vlm_steering_start_policy_server() {
  local default_cfg="$1"
  local default_ckpt="$2"
  shift 2
  local all_args=("$@")

  local cfg dir host port policy_gpu
  cfg="$(vlm_steering_extract_override "script.checkpoint_config" "${all_args[@]}")"
  dir="$(vlm_steering_extract_override "script.checkpoint_dir" "${all_args[@]}")"
  host="$(vlm_steering_extract_override "script.policy_host" "${all_args[@]}")"
  port="$(vlm_steering_extract_override "script.policy_port" "${all_args[@]}")"
  cfg="${cfg:-$default_cfg}"
  dir="${dir:-$default_ckpt}"
  host="${host:-localhost}"
  port="${port:-${POLICY_PORT:-8000}}"
  policy_gpu="${POLICY_GPU:-${DISPLAYED_GPU:-${INTERACTIVE_GPU:-${MANUAL_GPU:-0}}}}"

  mkdir -p "${OPENPI_ROOT}/logs"
  POLICY_SERVER_LOG="${OPENPI_ROOT}/logs/policy_server.port${port}.$(date +%Y%m%dT%H%M%S).$$.log"
  POLICY_PORT_EFFECTIVE="$port"

  echo "Starting Pi0 policy server: cfg=${cfg} dir=${dir} port=${port} gpu=${policy_gpu}"
  CUDA_VISIBLE_DEVICES="${policy_gpu}" "$OPENPI_PY" scripts/serve_policy.py \
    --env LIBERO \
    --port "$port" \
    policy:checkpoint \
    --policy.config "$cfg" \
    --policy.dir "$dir" \
    >"$POLICY_SERVER_LOG" 2>&1 &
  POLICY_SERVER_PID=$!

  local timeout_s elapsed
  timeout_s="${POLICY_SERVER_START_TIMEOUT_S:-600}"
  elapsed=0
  while true; do
    if vlm_steering_wait_for_port "$host" "$port" 1; then
      break
    fi
    if ! kill -0 "${POLICY_SERVER_PID}" 2>/dev/null; then
      echo "Policy server process exited before becoming ready. Log: $POLICY_SERVER_LOG" >&2
      tail -50 "$POLICY_SERVER_LOG" >&2 || true
      return 1
    fi
    elapsed=$((elapsed + 1))
    if (( elapsed % 10 == 0 )); then
      echo "Policy server still loading... ${elapsed}s elapsed (timeout ${timeout_s}s)."
    fi
    if (( elapsed >= timeout_s )); then
      echo "Policy server failed to become ready on ${host}:${port} within ${timeout_s}s. Log: $POLICY_SERVER_LOG" >&2
      tail -50 "$POLICY_SERVER_LOG" >&2 || true
      return 1
    fi
  done
  echo "Policy server ready on ${host}:${port} (pid=${POLICY_SERVER_PID}, elapsed=${elapsed}s)"
}

vlm_steering_stop_policy_server() {
  if [[ -n "${POLICY_SERVER_PID}" ]] && kill -0 "${POLICY_SERVER_PID}" 2>/dev/null; then
    echo "Stopping policy server (pid=${POLICY_SERVER_PID})"
    kill "${POLICY_SERVER_PID}" 2>/dev/null || true
  fi
}
