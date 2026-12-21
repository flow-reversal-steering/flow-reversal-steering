#!/usr/bin/env bash
# Sourced by ``run_*_task58.sh``: Gemini vs vLLM + shared vLLM start helper.
# Set ``VLM_MODEL`` (and optionally ``VLM_PORT``, ``VLLM_GPU``) before calling
# ``vlm_steering_detect_backend`` and ``vlm_steering_start_vllm_and_wait``.
#
# Ports: if ``VLM_PORT`` is unset or empty when starting vLLM, callers should run
# ``vlm_steering_maybe_assign_random_port`` to bind a random free localhost TCP port in
# ``[VLM_PORT_RANGE_LO, VLM_PORT_RANGE_HI]`` (defaults 8000–10000). Pin with ``VLM_PORT=8000``.

# Assign ``VLM_PORT`` to a random bindable port if unset or empty.
vlm_steering_pick_random_free_port() {
  local py
  py="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
  if [[ -z "$py" ]]; then
    echo "vlm_steering: ERROR: python3 or python required to pick a free port" >&2
    return 1
  fi
  "$py" -c "
import os, random, socket, sys
lo = int(os.environ.get('VLM_PORT_RANGE_LO', '8000'))
hi = int(os.environ.get('VLM_PORT_RANGE_HI', '10000'))
for _ in range(250):
    p = random.randint(lo, hi)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(('127.0.0.1', p))
    except OSError:
        s.close()
        continue
    s.close()
    print(p)
    sys.exit(0)
sys.exit(1)
"
}

vlm_steering_maybe_assign_random_port() {
  if [[ -n "${VLM_PORT:-}" ]]; then
    export VLM_PORT
    return 0
  fi
  VLM_PORT="$(vlm_steering_pick_random_free_port)" || return 1
  export VLM_PORT
  echo "vlm_steering: picked free VLM_PORT=${VLM_PORT} (range ${VLM_PORT_RANGE_LO:-8000}-${VLM_PORT_RANGE_HI:-10000}; set VLM_PORT to pin)"
}

vlm_steering_detect_backend() {
  local m
  m=$(printf '%s' "${VLM_MODEL:-}" | tr '[:upper:]' '[:lower:]')
  case "$m" in
  *gemini*) USE_GEMINI=1 ;;
  *) USE_GEMINI=0 ;;
  esac
}

# Start vLLM, wait until ``/v1/models`` responds. Sets global ``VLLM_PID`` for ``trap`` cleanup.
# Arg: log file path (directory is created; see uniqueness below). Uses: ``OPENPI_ROOT``,
# ``VLM_MODEL``, ``VLM_PORT``, ``VLLM_GPU``.
#
# **Log uniqueness:** by default the path is rewritten to
# ``<dir>/<stem>.port<port>.<timestamp>.<pid>.log`` so concurrent or repeated runs do not
# truncate or interleave the same file. Set ``VLLM_LOG_UNIQUE=0`` to use the argument path
# exactly (fixed ``logs/vllm_interactive.log``-style names). The resolved path is exported as
# ``VLLM_LOG`` for ``tail`` / debugging.
# Exits the shell with 1 on failure.
vlm_steering_start_vllm_and_wait() {
  local log_path=$1
  if [[ ! -d "${OPENPI_ROOT}/uv_vllm" ]]; then
    echo "ERROR: ${OPENPI_ROOT}/uv_vllm not found."
    return 1
  fi
  mkdir -p "$(dirname "$log_path")"
  # Redirects run after ``cd`` below; a relative ``log_path`` would target ``uv_vllm/...``
  # instead of repo ``logs/``. Resolve to absolute after creating the parent dir.
  log_path="$(cd "$(dirname "$log_path")" && pwd)/$(basename "$log_path")"
  if [[ "${VLLM_LOG_UNIQUE:-1}" != "0" ]]; then
    local _d _f _stem _ts
    _d="$(dirname "$log_path")"
    _f="$(basename "$log_path")"
    _ts="$(date +%Y%m%dT%H%M%S)"
    if [[ "$_f" == *.log ]]; then
      _stem="${_f%.log}"
      log_path="${_d}/${_stem}.port${VLM_PORT}.${_ts}.$$.log"
    else
      log_path="${_d}/${_f}.port${VLM_PORT}.${_ts}.$$"
    fi
  fi
  export VLLM_LOG="$log_path"
  cd "${OPENPI_ROOT}/uv_vllm" || return 1
  CUDA_VISIBLE_DEVICES="${VLLM_GPU}" uv run vllm serve "${VLM_MODEL}" \
    --port "${VLM_PORT}" \
    --trust-remote-code \
    --max_model_len 32768 \
    >"$log_path" 2>&1 &
  VLLM_PID=$!
  echo "  vLLM PID: $VLLM_PID (log: $log_path)"
  cd "${OPENPI_ROOT}" || return 1

  local i
  for i in $(seq 1 120); do
    if curl -s "http://localhost:${VLM_PORT}/v1/models" >/dev/null 2>&1; then
      echo "  vLLM ready after ${i}s"
      return 0
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      tail -50 "$log_path"
      return 1
    fi
    sleep 5
  done
  if ! curl -s "http://localhost:${VLM_PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM did not become ready. Check $log_path"
    return 1
  fi
  return 0
}
