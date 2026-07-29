#!/bin/bash
# Bounded wait/reap helpers for profiler wrapper processes.

_wam_validate_process_argument() {
  local label="$1" value="$2"
  if [[ "$label" == "pid" ]]; then
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
      printf 'FATAL: pid must be a positive integer (got %q)\n' "$value" >&2
      return 2
    fi
  elif [[ ! "$value" =~ ^[0-9]+$ ]]; then
    printf 'FATAL: %s must be a non-negative integer (got %q)\n' \
      "$label" "$value" >&2
    return 2
  fi
}

wam_process_active() {
  local pid="$1" proc_stat process_state probe_rc
  [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 2
  if kill -0 "$pid" 2>/dev/null; then
    probe_rc=0
  else
    probe_rc=$?
  fi
  (( probe_rc == 0 )) || return 1
  # A Linux zombie is terminal but remains visible to kill -0 until its shell
  # parent calls wait. Treat it as inactive so the guarded wait can reap it.
  # The child can disappear after kill -0. Put the /proc open itself inside a
  # conditional (and redirect stderr before opening the input) so an inherited
  # `set -e` or ERR trap cannot turn that benign race into a cleanup failure.
  if [[ -r /proc/self/stat ]]; then
    if IFS= read -r proc_stat 2>/dev/null < "/proc/$pid/stat"; then
      proc_stat="${proc_stat##*) }"
      process_state="${proc_stat%% *}"
      case "$process_state" in
        Z|X) return 1 ;;
      esac
    else
      return 1
    fi
  fi
  return 0
}

wam_wait_process_bounded() {
  local pid="$1" timeout_seconds="$2" elapsed=0
  _wam_validate_process_argument pid "$pid" || return $?
  _wam_validate_process_argument timeout_seconds "$timeout_seconds" || return $?
  while wam_process_active "$pid"; do
    if (( elapsed >= timeout_seconds )); then
      return 124
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  return 0
}

# On success these helpers return zero independently of the native child status.
# The caller reads WAM_PROCESS_CHILD_RC and WAM_PROCESS_PHASE.
WAM_PROCESS_CHILD_RC=""
WAM_PROCESS_PHASE=""

_wam_reap_child_status() {
  local pid="$1" child_rc
  # A child terminated by TERM normally makes wait return 143. Keep wait in a
  # conditional so an importing caller's `set -e` and ERR trap do not turn that
  # expected native child status into an early exit from cleanup.
  if wait "$pid" 2>/dev/null; then
    child_rc=0
  else
    child_rc=$?
  fi
  WAM_PROCESS_CHILD_RC="$child_rc"
  return 0
}

wam_wait_and_reap_child_bounded() {
  local pid="$1" timeout_seconds="$2" bounded_rc
  WAM_PROCESS_CHILD_RC=""
  WAM_PROCESS_PHASE="natural-wait"
  if wam_wait_process_bounded "$pid" "$timeout_seconds"; then
    bounded_rc=0
  else
    bounded_rc=$?
  fi
  if (( bounded_rc != 0 )); then
    return "$bounded_rc"
  fi
  # wait cannot block here: the bounded poll observed an exited/Linux-zombie
  # child. It is kept in this helper so every call site inherits that guard.
  _wam_reap_child_status "$pid"
  WAM_PROCESS_PHASE="natural"
  return 0
}

wam_terminate_and_reap_child_bounded() {
  local pid="$1" term_grace_seconds="$2" kill_grace_seconds="$3"
  local active_rc bounded_rc signal_rc
  WAM_PROCESS_CHILD_RC=""
  WAM_PROCESS_PHASE="term"
  _wam_validate_process_argument pid "$pid" || return $?
  _wam_validate_process_argument term_grace_seconds "$term_grace_seconds" || return $?
  _wam_validate_process_argument kill_grace_seconds "$kill_grace_seconds" || return $?

  if wam_process_active "$pid"; then
    active_rc=0
  else
    active_rc=$?
  fi
  if (( active_rc != 0 )); then
    if (( active_rc != 1 )); then
      return "$active_rc"
    fi
    _wam_reap_child_status "$pid"
    WAM_PROCESS_PHASE="already-exited"
    return 0
  fi

  # ESRCH is a benign race with natural child exit. Capture it conditionally so
  # it cannot fire an inherited ERR trap; the bounded poll and wait below still
  # establish and reap the actual child status.
  if kill -TERM "$pid" 2>/dev/null; then
    signal_rc=0
  else
    signal_rc=$?
  fi
  if wam_wait_process_bounded "$pid" "$term_grace_seconds"; then
    bounded_rc=0
  else
    bounded_rc=$?
  fi
  if (( bounded_rc == 0 )); then
    _wam_reap_child_status "$pid"
    WAM_PROCESS_PHASE="term"
    return 0
  fi
  if (( bounded_rc != 124 )); then
    return "$bounded_rc"
  fi

  WAM_PROCESS_PHASE="kill"
  if kill -KILL "$pid" 2>/dev/null; then
    signal_rc=0
  else
    signal_rc=$?
  fi
  if wam_wait_process_bounded "$pid" "$kill_grace_seconds"; then
    bounded_rc=0
  else
    bounded_rc=$?
  fi
  if (( bounded_rc == 0 )); then
    _wam_reap_child_status "$pid"
    WAM_PROCESS_PHASE="kill"
    return 0
  fi
  WAM_PROCESS_PHASE="deadline"
  return "$bounded_rc"
}
