#!/usr/bin/env bash
# Shared NSCC ASPIRE 2A SSH/rsync/PBS helpers for PhonoCode.
# Strictly enforces non-interactive ControlMaster SSH (BatchMode=yes, zero passwords).

set -euo pipefail

HPC_HOST="${HPC_HOST:-aspire2a}"
HPC_USER="${HPC_USER:-veer001}"
HPC_PROJECT="${HPC_PROJECT:-personal-veer001}"
HPC_QUEUE="${HPC_QUEUE:-normal}"

HPC_FROZEN_DIR="${HPC_FROZEN_DIR:-/home/users/ntu/veer001/phonocode_frozen}"
HPC_BASE_MODEL_DIR="${HPC_BASE_MODEL_DIR:-/home/users/ntu/veer001/phonocode_frozen/chatterbox_base}"
HPC_SCRATCH_DIR="${HPC_SCRATCH_DIR:-/scratch/users/ntu/veer001/phonocode}"
HPC_CODE_DIR="${HPC_CODE_DIR:-/scratch/users/ntu/veer001/phonocode/repo}"
HPC_RUNS_DIR="${HPC_RUNS_DIR:-/scratch/users/ntu/veer001/phonocode/runs}"
HPC_WORKER_DIR="${HPC_WORKER_DIR:-/scratch/users/ntu/veer001/phonocode/worker}"
HPC_WORKER_QUEUE_DIR="${HPC_WORKER_QUEUE_DIR:-${HPC_WORKER_DIR}/queue}"
HPC_WORKER_INFLIGHT_DIR="${HPC_WORKER_INFLIGHT_DIR:-${HPC_WORKER_DIR}/inflight}"
HPC_WORKER_RESULTS_DIR="${HPC_WORKER_RESULTS_DIR:-${HPC_WORKER_DIR}/results}"
HPC_WORKER_STATUS_FILE="${HPC_WORKER_STATUS_FILE:-${HPC_WORKER_DIR}/status.json}"

# Verify that an active SSH ControlMaster socket exists for aspire2a.
# Fails fast with clear recovery instructions rather than hanging on OTP/password prompts.
check_aspire2a_socket() {
  if ! ssh -o BatchMode=yes -O check aspire2a >/dev/null 2>&1; then
    cat >&2 <<'EOF'
[ERROR] SSH ControlMaster socket for 'aspire2a' is NOT active or has expired.
PhonoCode never prompts for passwords or OTP inside automated scripts.

Recovery instructions:
  1. In a separate interactive terminal, re-establish your ControlMaster session:
       ssh -MNf aspire2a
     (or run `ssh aspire2a` and keep that session open if ControlPersist is configured)
  2. Verify the socket is alive:
       ssh -o BatchMode=yes -O check aspire2a
  3. Re-run this command.
EOF
    return 1
  fi
}

# Execute a remote command on ASPIRE 2A login node strictly in non-interactive BatchMode.
hpc_ssh() {
  if [ "$#" -eq 0 ]; then
    echo "[ERROR] hpc_ssh requires a remote command." >&2
    return 2
  fi
  ssh -o BatchMode=yes aspire2a "$@"
}

# List PBS jobs owned by veer001.
hpc_qstat() {
  hpc_ssh "qstat -u ${HPC_USER}"
}

# Inspect key PBS Pro status fields for a specific job ID.
hpc_job_info() {
  if [ "$#" -lt 1 ] || [ -z "${1:-}" ]; then
    echo "Usage: hpc_job_info <JOB_ID>" >&2
    return 2
  fi
  local job_id="$1"
  hpc_ssh "qstat -fx '${job_id}' | egrep 'job_state =|Exit_status =|resources_used.walltime =|exec_host =|comment ='"
}

# Sync a local file or directory into /scratch/users/ntu/veer001/phonocode/<remote_subpath>.
# Usage: hpc_rsync_to_scratch <local_src> <remote_subpath_under_scratch> [extra_rsync_args...]
hpc_rsync_to_scratch() {
  if [ "$#" -lt 2 ]; then
    echo "Usage: hpc_rsync_to_scratch <local_src> <remote_subpath> [extra_rsync_args...]" >&2
    return 2
  fi
  local local_src="$1"
  local remote_subpath="$2"
  shift 2

  # Normalize subpath and refuse path traversal outside HPC_SCRATCH_DIR.
  remote_subpath="${remote_subpath#/}"
  case "${remote_subpath}" in
    *".."*)
      echo "[ERROR] Refusing path traversal in remote_subpath: ${remote_subpath}" >&2
      return 2
      ;;
  esac

  local remote_dest="${HPC_SCRATCH_DIR}/${remote_subpath}"
  hpc_ssh "mkdir -p '${remote_dest%/}'"

  rsync -az -e "ssh -o BatchMode=yes" \
    --exclude='.git' \
    --exclude='.git/' \
    --exclude='.worktrees' \
    --exclude='.worktrees/' \
    --exclude='runs/' \
    --exclude='*.wav' \
    --exclude='*heldout*' \
    --exclude='__pycache__/' \
    --exclude='.pytest_cache/' \
    --exclude='.venv/' \
    --exclude='venv/' \
    ${1+"$@"} \
    "${local_src}" \
    "aspire2a:${remote_dest}"
}

# Sync artifacts back from /scratch/users/ntu/veer001/phonocode/<remote_subpath> to local_dest.
# Usage: hpc_rsync_from_scratch <remote_subpath_under_scratch> <local_dest> [extra_rsync_args...]
hpc_rsync_from_scratch() {
  if [ "$#" -lt 2 ]; then
    echo "Usage: hpc_rsync_from_scratch <remote_subpath> <local_dest> [extra_rsync_args...]" >&2
    return 2
  fi
  local remote_subpath="$1"
  local local_dest="$2"
  shift 2

  remote_subpath="${remote_subpath#/}"
  case "${remote_subpath}" in
    *".."*)
      echo "[ERROR] Refusing path traversal in remote_subpath: ${remote_subpath}" >&2
      return 2
      ;;
  esac

  mkdir -p "${local_dest}"
  local remote_src="${HPC_SCRATCH_DIR}/${remote_subpath}"

  rsync -az -e "ssh -o BatchMode=yes" \
    --exclude='*heldout*' \
    ${1+"$@"} \
    "aspire2a:${remote_src}" \
    "${local_dest}"
}
