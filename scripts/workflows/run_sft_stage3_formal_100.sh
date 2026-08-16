#!/usr/bin/env bash
# Run the Stage-3 formal rollouts on Linux with resumable, audited execution.

set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
MAX_PROCESS_RETRIES="${MAX_PROCESS_RETRIES:-200}"
RETRY_DELAY_SECONDS="${RETRY_DELAY_SECONDS:-30}"
RATIONALE_TEMPERATURE="${RATIONALE_TEMPERATURE:-0.6}"
GENERATION_MODE="${GENERATION_MODE:-candidate_rerank}"

CHECKPOINT="checkpoints/sft_stage3/final"
TRAJECTORY_ROOT="traj_rd/formal_100/sft_stage3"
LOG_ROOT="artifacts/sft_stage3_formal_100"
RUNNER="baselines/run_laiql_formal_100.py"
SEEDS=(42 43 44)
LESSONS_PER_SEED=10

usage() {
    cat <<'EOF'
Usage: scripts/workflows/run_sft_stage3_formal_100.sh [options]

Options:
  --python PATH              Python executable (default: .venv/bin/python)
  --temperature FLOAT        Rationale sampling temperature (default: 0.6)
  --generation-mode MODE     direct or candidate_rerank (default: candidate_rerank)
  --max-retries N            Maximum process retries per seed (default: 200)
  --retry-delay SECONDS      Delay between retries (default: 30)
  -h, --help                 Show this help

The inference code reads DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, and optionally
DEEPSEEK_MODEL from the repository-root .env file.
EOF
}

while (($#)); do
    case "$1" in
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --temperature)
            RATIONALE_TEMPERATURE="$2"
            shift 2
            ;;
        --generation-mode)
            GENERATION_MODE="$2"
            shift 2
            ;;
        --max-retries)
            MAX_PROCESS_RETRIES="$2"
            shift 2
            ;;
        --retry-delay)
            RETRY_DELAY_SECONDS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$GENERATION_MODE" != "direct" && "$GENERATION_MODE" != "candidate_rerank" ]]; then
    echo "--generation-mode must be direct or candidate_rerank" >&2
    exit 2
fi
if [[ ! "$MAX_PROCESS_RETRIES" =~ ^[1-9][0-9]*$ ]]; then
    echo "--max-retries must be a positive integer" >&2
    exit 2
fi
if [[ ! "$RETRY_DELAY_SECONDS" =~ ^[0-9]+$ ]]; then
    echo "--retry-delay must be a non-negative integer" >&2
    exit 2
fi

cd "$ROOT"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable not found or not executable: $PYTHON_BIN" >&2
    exit 2
fi
if ! "$PYTHON_BIN" -c 'import sys; value=float(sys.argv[1]); assert value >= 0' \
    "$RATIONALE_TEMPERATURE" 2>/dev/null; then
    echo "--temperature must be a non-negative number" >&2
    exit 2
fi

mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_ROOT/stdout.log") \
     2> >(tee -a "$LOG_ROOT/stderr.log" >&2)

CURRENT_SEED=""
CURRENT_ATTEMPT=""

get_valid_trajectory_count() {
    local seed="$1"
    "$PYTHON_BIN" - "$seed" "$TRAJECTORY_ROOT" "$CHECKPOINT" \
        "$GENERATION_MODE" "$RATIONALE_TEMPERATURE" "$LESSONS_PER_SEED" <<'PY'
import json
import math
import sys
from pathlib import Path

seed = int(sys.argv[1])
trajectory_root = Path(sys.argv[2])
checkpoint = sys.argv[3].replace("\\", "/")
generation_mode = sys.argv[4]
temperature = float(sys.argv[5])
lessons_per_seed = int(sys.argv[6])

valid = 0
directory = trajectory_root / f"seed{seed}"
for path in sorted(directory.glob("*.json")):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        config = value.get("config") or {}
        config_checkpoint = str(config.get("checkpoint", "")).replace("\\", "/")
        records = value.get("turn_records")
        turn_count = len(records) if isinstance(records, list) else -1
        ended_by = value.get("ended_by")
        turn_count_valid = (
            (ended_by == "max_steps" and turn_count == 100)
            or (ended_by == "END" and 50 <= turn_count <= 100)
        )
        if (
            value.get("system_id") == "sft_stage3"
            and value.get("generation_seed") == seed
            and config_checkpoint == checkpoint
            and config.get("generation_mode") == generation_mode
            and math.isclose(
                float(config.get("rationale_temperature", -1)),
                temperature,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            and config.get("role_api_provider") == "deepseek"
            and bool(config.get("student_model"))
            and config.get("student_model") == config.get("teacher_model")
            and config.get("max_steps") == 100
            and config.get("end_min_step") == 50
            and turn_count_valid
        ):
            valid += 1
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        continue

if valid > lessons_per_seed:
    raise SystemExit(f"unexpected valid trajectory count: {valid} > {lessons_per_seed}")
print(valid)
PY
}

write_status() {
    local status="$1"
    local current_seed="${2:-}"
    local attempt="${3:-}"
    local message="${4:-}"
    local count42 count43 count44
    count42="$(get_valid_trajectory_count 42)"
    count43="$(get_valid_trajectory_count 43)"
    count44="$(get_valid_trajectory_count 44)"

    "$PYTHON_BIN" - "$LOG_ROOT/run.json" "$status" "$current_seed" "$attempt" \
        "$message" "$count42" "$count43" "$count44" "$CHECKPOINT" \
        "$RATIONALE_TEMPERATURE" "$GENERATION_MODE" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    output,
    status,
    current_seed,
    attempt,
    message,
    count42,
    count43,
    count44,
    checkpoint,
    temperature,
    generation_mode,
) = sys.argv[1:]

value = {
    "pid": os.getppid(),
    "updated_at": datetime.now(timezone.utc).astimezone().isoformat(),
    "status": status,
    "checkpoint": checkpoint,
    "current_seed": int(current_seed) if current_seed else None,
    "attempt": int(attempt) if attempt else None,
    "completed_trajectories": {
        "seed42": int(count42),
        "seed43": int(count43),
        "seed44": int(count44),
    },
    "target_per_seed": 10,
    "rationale_temperature": float(temperature),
    "generation_mode": generation_mode,
    "role_api_provider": "deepseek",
    "message": message,
}
path = Path(output)
temporary = path.with_suffix(path.suffix + ".tmp")
temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
temporary.replace(path)
PY
}

handle_interrupt() {
    trap - INT TERM
    write_status "interrupted" "$CURRENT_SEED" "$CURRENT_ATTEMPT" "received termination signal" || true
    echo "Interrupted; completed trajectories and step checkpoints are preserved." >&2
    exit 130
}
trap handle_interrupt INT TERM

run_all() {
    local seed attempt count exit_code
    for seed in "${SEEDS[@]}"; do
        CURRENT_SEED="$seed"
        for ((attempt = 1; attempt <= MAX_PROCESS_RETRIES; attempt++)); do
            CURRENT_ATTEMPT="$attempt"
            count="$(get_valid_trajectory_count "$seed")"
            if ((count == LESSONS_PER_SEED)); then
                break
            fi

            write_status "running" "$seed" "$attempt" "$count/$LESSONS_PER_SEED complete"
            echo "Starting seed=$seed attempt=$attempt valid=$count/$LESSONS_PER_SEED"
            if "$PYTHON_BIN" "$RUNNER" \
                --seed "$seed" \
                --checkpoint "$CHECKPOINT" \
                --system-id sft_stage3 \
                --trajectory-root "$TRAJECTORY_ROOT" \
                --generation-mode "$GENERATION_MODE" \
                --rationale-temperature "$RATIONALE_TEMPERATURE"; then
                exit_code=0
            else
                exit_code=$?
            fi

            count="$(get_valid_trajectory_count "$seed")"
            if ((exit_code == 0 && count == LESSONS_PER_SEED)); then
                break
            fi
            if ((attempt == MAX_PROCESS_RETRIES)); then
                echo "seed=$seed incomplete after $attempt attempts; valid=$count/$LESSONS_PER_SEED exit=$exit_code" >&2
                return 1
            fi
            write_status "cooldown" "$seed" "$attempt" \
                "valid=$count/$LESSONS_PER_SEED, exit=$exit_code"
            sleep "$RETRY_DELAY_SECONDS"
        done
    done

    for seed in "${SEEDS[@]}"; do
        count="$(get_valid_trajectory_count "$seed")"
        if ((count != LESSONS_PER_SEED)); then
            echo "Final audit failed for seed=$seed: $count/$LESSONS_PER_SEED valid" >&2
            return 1
        fi
    done
}

echo "Linux Stage-3 rollout workflow"
echo "Python: $PYTHON_BIN"
echo "Checkpoint: $CHECKPOINT"
echo "Provider: deepseek"
echo "Generation mode: $GENERATION_MODE"
echo "Rationale temperature: $RATIONALE_TEMPERATURE"

if run_all; then
    CURRENT_SEED=""
    CURRENT_ATTEMPT=""
    write_status "complete" "" "" "30 formal trajectories complete and audited"
    echo "All 30 formal trajectories completed and passed audit."
else
    exit_code=$?
    write_status "failed" "$CURRENT_SEED" "$CURRENT_ATTEMPT" "workflow failed with exit=$exit_code" || true
    exit "$exit_code"
fi
