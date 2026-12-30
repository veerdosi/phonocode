#!/usr/bin/env bash
# Local CLI client for the ASPIRE 2A Option B persistent 1-GPU warm worker.
# Syncs local repo changes to scratch, verifies a live warm worker via status.json,
# submits an atomic JSON RPC request into worker/queue/, waits for <job_id>.done.json,
# and rsyncs metrics.json, logs, and .wav artifacts back into local runs/<exp_id>/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=scripts/hpc_common.sh
source "${SCRIPT_DIR}/hpc_common.sh"

TASK=""
EXP_ID=""
PAYLOAD_JSON="{}"
PAYLOAD_FILE=""
WEIGHTS_PATH=""
TIMEOUT_SEC=900
POLL_INTERVAL_SEC=2
MAX_HEARTBEAT_AGE_SEC=180
SKIP_SYNC=0
SKIP_PULL=0
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
Usage: scripts/remote_run.sh --task <TASK> [options]

Tasks:
  synth | eval_dev | probe | reload_weights | shutdown

Options:
  --task <name>            RPC task name (required).
  --exp-id <id>            Experiment ID for remote & local runs/<exp_id>/ (default: <task>_<utc_ts>).
  --payload <json>         JSON object string for request payload (default: '{}').
  --payload-file <path>    Read request payload JSON from file.
  --weights <path|base>    Convenience shortcut setting payload.weights_path.
  --timeout <sec>          Max seconds to wait for <job_id>.done.json (default: 900).
  --poll-interval <sec>    Remote poll interval in seconds (default: 2).
  --no-sync                Skip rsyncing local code to scratch before submitting.
  --no-pull                Skip rsyncing runs/<exp_id>/ back locally after completion.
  -h, --help               Show this help message.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --task)
      TASK="${2:-}"
      shift 2
      ;;
    --exp-id)
      EXP_ID="${2:-}"
      shift 2
      ;;
    --payload)
      PAYLOAD_JSON="${2:-}"
      shift 2
      ;;
    --payload-file)
      PAYLOAD_FILE="${2:-}"
      shift 2
      ;;
    --weights)
      WEIGHTS_PATH="${2:-}"
      shift 2
      ;;
    --timeout)
      TIMEOUT_SEC="${2:-}"
      shift 2
      ;;
    --poll-interval)
      POLL_INTERVAL_SEC="${2:-}"
      shift 2
      ;;
    --no-sync)
      SKIP_SYNC=1
      shift
      ;;
    --no-pull)
      SKIP_PULL=1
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

case "${TASK}" in
  synth|eval_dev|probe|reload_weights|shutdown)
    ;;
  *)
    echo "[ERROR] Invalid or missing --task '${TASK}'. Expected: synth|eval_dev|probe|reload_weights|shutdown" >&2
    usage >&2
    exit 2
    ;;
esac

if [ -n "${PAYLOAD_FILE}" ]; then
  if [ ! -f "${PAYLOAD_FILE}" ]; then
    echo "[ERROR] Payload file not found: ${PAYLOAD_FILE}" >&2
    exit 2
  fi
  PAYLOAD_JSON="$(cat "${PAYLOAD_FILE}")"
fi

UTC_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if [ -z "${EXP_ID}" ]; then
  EXP_ID="${TASK}_${UTC_STAMP}"
fi
JOB_ID="${EXP_ID}_$$"
REMOTE_RUN_DIR="${HPC_RUNS_DIR}/${EXP_ID}"
LOCAL_RUN_DIR="${REPO_ROOT}/runs/${EXP_ID}"

echo "==> [1/6] Checking ASPIRE 2A ControlMaster socket"
check_aspire2a_socket

if [ "${SKIP_SYNC}" -eq 0 ]; then
  echo "==> [2/6] Syncing code to ${HPC_CODE_DIR} (excluding .git, .worktrees, runs/, *.wav, *heldout*)"
  hpc_rsync_to_scratch "${REPO_ROOT}/" "repo/" --delete
else
  echo "==> [2/6] Skipping code sync (--no-sync)"
fi

echo "==> [3/6] Checking live Option B warm worker (${HPC_WORKER_STATUS_FILE})"
STATUS_RAW="$(hpc_ssh "if [ -f '${HPC_WORKER_STATUS_FILE}' ]; then cat '${HPC_WORKER_STATUS_FILE}'; else exit 42; fi" 2>/dev/null)" || {
  cat >&2 <<'EOF'
[ERROR] No live warm worker detected (worker/status.json not found on scratch).
Start a 1-GPU warm worker first:
  ssh -o BatchMode=yes aspire2a "qsub /scratch/users/ntu/veer001/phonocode/repo/scripts/start_warm_worker.pbs"
EOF
  exit 1
}

WORKER_PBS_ID="$("${PYTHON_BIN}" - "${STATUS_RAW}" "${MAX_HEARTBEAT_AGE_SEC}" <<'PYEOF'
import json
import sys
from datetime import datetime, timezone

raw = sys.argv[1]
max_age = float(sys.argv[2])
try:
    st = json.loads(raw)
except Exception as exc:
    print(f"[ERROR] Could not parse worker/status.json: {exc}", file=sys.stderr)
    sys.exit(1)

state = st.get("state", "unknown")
pbs_id = st.get("PBS_JOBID", "unknown")
hb = st.get("heartbeat") or st.get("heartbeat_at")
loaded = st.get("loaded_weights", "unknown")
idle_rem = st.get("idle_remaining_sec", "unknown")

if state not in ("starting", "idle", "busy"):
    print(
        f"[ERROR] Warm worker is not accepting jobs (state={state!r}, PBS_JOBID={pbs_id}).\n"
        f"Start a new warm worker with: qsub /scratch/users/ntu/veer001/phonocode/repo/scripts/start_warm_worker.pbs",
        file=sys.stderr,
    )
    sys.exit(1)

if hb:
    try:
        hb_dt = datetime.fromisoformat(hb.replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - hb_dt).total_seconds()
        if age > max_age:
            print(
                f"[ERROR] Warm worker heartbeat is stale ({age:.0f}s old > {max_age:.0f}s, PBS_JOBID={pbs_id}).\n"
                f"Check `qstat -u veer001` or start a fresh warm worker.",
                file=sys.stderr,
            )
            sys.exit(1)
    except ValueError:
        pass

print(f"    Worker alive: PBS_JOBID={pbs_id} state={state} loaded_weights={loaded} idle_remaining={idle_rem}s", file=sys.stderr)
print(pbs_id)
PYEOF
)"

echo "==> [4/6] Submitting atomic RPC request (job_id=${JOB_ID}, task=${TASK})"
LOCAL_TMP_REQ="$(mktemp "${TMPDIR:-/tmp}/phonocode_req_${JOB_ID}.XXXXXX.json")"
trap 'rm -f "${LOCAL_TMP_REQ}"' EXIT

"${PYTHON_BIN}" - "${LOCAL_TMP_REQ}" "${JOB_ID}" "${TASK}" "${TIMEOUT_SEC}" "${EXP_ID}" "${REMOTE_RUN_DIR}" "${PAYLOAD_JSON}" "${WEIGHTS_PATH}" <<'PYEOF'
import json
import sys
from datetime import datetime, timezone

out_path, job_id, task, timeout_s, exp_id, remote_run_dir, payload_raw, weights_path = sys.argv[1:]
payload = json.loads(payload_raw)
if not isinstance(payload, dict):
    raise SystemExit("[ERROR] --payload must decode to a JSON object")

payload.setdefault("exp_id", exp_id)
if task in ("synth", "eval_dev", "probe"):
    payload.setdefault("output_dir", remote_run_dir)
if weights_path:
    payload["weights_path"] = weights_path

req = {
    "schema_version": "1.0",
    "job_id": job_id,
    "task": task,
    "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "timeout_s": int(timeout_s),
    "payload": payload,
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(req, fh, indent=2, sort_keys=True)
    fh.write("\n")
PYEOF

REMOTE_TMP_REQ="${HPC_WORKER_QUEUE_DIR}/.${JOB_ID}.json.tmp"
REMOTE_FINAL_REQ="${HPC_WORKER_QUEUE_DIR}/${JOB_ID}.json"
REMOTE_DONE_JSON="${HPC_WORKER_RESULTS_DIR}/${JOB_ID}.done.json"

hpc_ssh "mkdir -p '${HPC_WORKER_QUEUE_DIR}' '${HPC_WORKER_RESULTS_DIR}' '${REMOTE_RUN_DIR}'"
rsync -az -e "ssh -o BatchMode=yes" "${LOCAL_TMP_REQ}" "aspire2a:${REMOTE_TMP_REQ}"
hpc_ssh "mv '${REMOTE_TMP_REQ}' '${REMOTE_FINAL_REQ}'"

echo "==> [5/6] Waiting for result (${REMOTE_DONE_JSON}, timeout=${TIMEOUT_SEC}s)"
START_EPOCH="$(date +%s)"
while true; do
  if hpc_ssh "test -f '${REMOTE_DONE_JSON}'"; then
    break
  fi
  NOW_EPOCH="$(date +%s)"
  ELAPSED="$((NOW_EPOCH - START_EPOCH))"
  if [ "${ELAPSED}" -ge "${TIMEOUT_SEC}" ]; then
    echo "[ERROR] Timed out after ${TIMEOUT_SEC}s waiting for ${REMOTE_DONE_JSON} (worker PBS_JOBID=${WORKER_PBS_ID})." >&2
    exit 124
  fi
  sleep "${POLL_INTERVAL_SEC}"
done

mkdir -p "${LOCAL_RUN_DIR}"
LOCAL_DONE_JSON="${LOCAL_RUN_DIR}/${JOB_ID}.done.json"
rsync -az -e "ssh -o BatchMode=yes" "aspire2a:${REMOTE_DONE_JSON}" "${LOCAL_DONE_JSON}"

if [ "${SKIP_PULL}" -eq 0 ] && [ "${TASK}" != "shutdown" ] && [ "${TASK}" != "reload_weights" ]; then
  echo "==> [6/6] Pulling metrics.json, logs, and .wav artifacts into ${LOCAL_RUN_DIR}/"
  hpc_rsync_from_scratch "runs/${EXP_ID}/" "${LOCAL_RUN_DIR}/" \
    --include='*/' \
    --include='metrics.json' \
    --include='*.json' \
    --include='*.jsonl' \
    --include='*.log' \
    --include='*.wav' \
    --include='*.npz' \
    --exclude='*' || true
else
  echo "==> [6/6] Skipping artifact pull for task=${TASK}"
fi

"${PYTHON_BIN}" - "${LOCAL_DONE_JSON}" <<'PYEOF'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    resp = json.load(fh)

status = resp.get("status")
duration = resp.get("duration_s")
print(f"==> RPC completed: job_id={resp.get('job_id')} status={status} duration={duration}s")
if status != "ok":
    print(f"[ERROR] Remote task failed: {resp.get('error')}", file=sys.stderr)
    sys.exit(1)
PYEOF
