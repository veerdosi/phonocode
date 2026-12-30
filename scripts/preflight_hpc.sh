#!/usr/bin/env bash
# Read-only NSCC ASPIRE 2A preflight check.
# Inspects ControlMaster health, queues, modules, storage quotas, and worker status.
# NEVER executes compute, pip installs, model loading, or downloads on the login node.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/hpc_common.sh
source "${SCRIPT_DIR}/hpc_common.sh"

CHECK_AI_QUEUE=0

usage() {
  cat <<'EOF'
Usage: scripts/preflight_hpc.sh [--check-ai-queue] [--help]

Read-only ASPIRE 2A environment preflight:
  - Verifies SSH ControlMaster socket (`ssh -O check aspire2a`)
  - Inspects PBS queues, current user jobs, required software modules, and storage
  - Checks Option B warm worker status.json (if present)

Options:
  --check-ai-queue   Test whether project personal-veer001 is permitted on `-q ai`
                     (inspects `qstat -Qf ai` and performs an immediate held no-op
                     admission check `qsub -h ... /bin/true` followed by `qdel`,
                     running zero compute on login or compute nodes).
  -h, --help         Show this help message.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --check-ai-queue)
      CHECK_AI_QUEUE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

echo "==> [1/6] Checking SSH ControlMaster socket (aspire2a)"
check_aspire2a_socket
echo "    ControlMaster socket is active."

echo "==> [2/6] Checking login host and identity (read-only)"
hpc_ssh "hostname && id"

echo "==> [3/6] Inspecting PBS queues and active jobs for ${HPC_USER}"
hpc_ssh "qstat -q"
echo "--- Active jobs (${HPC_USER}) ---"
hpc_qstat || true

echo "==> [4/6] Checking required software modules (read-only)"
hpc_ssh "bash -lc 'for m in python/3.11.7-gcc11 cuda/12.2.2 ffmpeg/5.0.1; do module avail \"\$m\" 2>&1 | head -n 5; done'" || true

echo "==> [5/6] Inspecting home/frozen and scratch storage (read-only)"
hpc_ssh "df -h /home/users/ntu/${HPC_USER} /scratch/users/ntu/${HPC_USER}"
hpc_ssh "echo '--- frozen_dir (${HPC_FROZEN_DIR}) ---'; ls -la '${HPC_FROZEN_DIR}' 2>/dev/null || echo '(not created yet)'"
hpc_ssh "echo '--- base_model_dir (${HPC_BASE_MODEL_DIR}) ---'; ls -la '${HPC_BASE_MODEL_DIR}' 2>/dev/null || echo '(not downloaded yet)'"
hpc_ssh "echo '--- scratch_dir (${HPC_SCRATCH_DIR}) ---'; ls -la '${HPC_SCRATCH_DIR}' 2>/dev/null || echo '(not created yet)'"

echo "==> [6/6] Checking Option B warm worker status (${HPC_WORKER_STATUS_FILE})"
hpc_ssh "if [ -f '${HPC_WORKER_STATUS_FILE}' ]; then cat '${HPC_WORKER_STATUS_FILE}'; else echo '(no warm worker status.json found)'; fi"

if [ "${CHECK_AI_QUEUE}" -eq 1 ]; then
  echo ""
  echo "==> [--check-ai-queue] Inspecting '-q ai' queue policy for ${HPC_PROJECT}"
  hpc_ssh "qstat -Qf ai | egrep 'Queue:|queue_type|enabled|started|acl_|resources_max|max_run' || true"

  echo "==> [--check-ai-queue] Testing PBS admission control for '-P ${HPC_PROJECT} -q ai' (held no-op, zero compute)"
  if probe_out="$(hpc_ssh "set -euo pipefail; jid=\$(qsub -h -P '${HPC_PROJECT}' -q ai -l select=1:ngpus=1 -l walltime=00:01:00 -N phonocode_ai_acl -- /bin/true); echo \"\$jid\"; qdel \"\$jid\" >/dev/null 2>&1 || true" 2>&1)"; then
    echo "    [OK] Project ${HPC_PROJECT} IS permitted on '-q ai' (held probe ${probe_out} immediately deleted)."
  else
    echo "    [INFO] Project ${HPC_PROJECT} is NOT permitted on '-q ai' (or queue rejected probe): ${probe_out}"
    echo "    [INFO] Keep default '-q normal' in config/hpc.yaml and scripts/start_warm_worker.pbs."
  fi
fi

echo "==> Preflight complete."
