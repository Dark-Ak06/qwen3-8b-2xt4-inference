#!/usr/bin/env bash
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

[[ $# -eq 1 || ( $# -eq 2 && $2 == --quality-only ) ]] || fail 'Usage: bash scripts/run_all.sh <experiment_name> [--quality-only]'
experiment=$1
quality_only=0
if [[ $# -eq 2 ]]; then
    quality_only=1
fi
case "$experiment" in
    ''|.|..|*/*|*\\*|*$'\n'*|*$'\r'*) fail 'Experiment name must be a single directory name.' ;;
esac
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

set -a
source configs/default.env
if [[ -n ${CONFIG_FILE:-} ]]; then
    [[ $CONFIG_FILE == /* ]] || CONFIG_FILE=./$CONFIG_FILE
    [[ -r $CONFIG_FILE ]] || fail "Config file not found: $CONFIG_FILE"
    source "$CONFIG_FILE"
fi
read -r -a ports <<< "${PORTS//,/ }"
[[ ${#ports[@]} -eq 3 ]] || fail 'PORTS must list the router, replica 0, and replica 1 ports.'
BACKENDS=${BACKENDS:-http://127.0.0.1:${ports[1]},http://127.0.0.1:${ports[2]}}
BASE_URL=${BASE_URL:-http://127.0.0.1:${ports[0]}}
BASE_URL=${BASE_URL%/}
BASE_URL=${BASE_URL%/v1}
PYTHON_BIN=${PYTHON_BIN:-python3}
set +a
case "$SCENARIOS" in
    S3,S1,S2,S4|S1|S2|S3|S4) ;;
    *) fail 'Use the full scenario order or one of S1, S2, S3, or S4 for diagnostics.' ;;
esac
run_quality=${RUN_QUALITY:-1}
[[ $run_quality == 0 || $run_quality == 1 ]] || fail 'RUN_QUALITY must be 0 or 1.'
[[ $quality_only == 0 || $run_quality == 1 ]] || fail 'Quality-only mode requires quality validation.'
[[ $SCENARIOS != S3,S1,S2,S4 || $run_quality == 1 ]] || fail 'A full run requires quality validation.'

missing=0
for input in "$QUALITY_SCRIPT" "$LOADGEN_SCRIPT" "$SCORE_SCRIPT" "$BASELINE_JSON"; do
    if [[ ! -f $input || ! -r $input ]]; then
        printf 'Missing benchmark input: %s\n' "$input" >&2
        missing=1
    fi
done
((missing == 0)) || exit 1

commit=unavailable
if git_root=$(git rev-parse --show-toplevel 2>/dev/null) && [[ $git_root == "$PWD" ]]; then
    commit=$(git rev-parse --verify HEAD)
fi
mkdir -p -- "$RESULTS_DIR"
output_dir="$(cd -- "$RESULTS_DIR" && pwd)/$experiment"
mkdir -- "$output_dir" || fail "Could not create a fresh results directory: $output_dir"
printf '%s\n' "$commit" > "$output_dir/git_commit.txt"
cp -- "$BASELINE_JSON" "$output_dir/baseline.json"
(
    umask 077
    {
        printf '# Benchmark driver settings.\n'
        for key in BASELINE_JSON BASE_URL LOADGEN_SCRIPT PYTHON_BIN QUALITY_SCRIPT SCENARIOS SCORE_SCRIPT; do
            printf '%s=%q\n' "$key" "${!key}"
        done
        printf 'RUN_QUALITY=%q\n' "$run_quality"
        if [[ -n ${SERVING_ENV_FILE:-} ]]; then
            cat -- "$SERVING_ENV_FILE"
        else
            printf '# Serving settings are recorded by the managed experiment runner.\n'
        fi
    } > "$output_dir/active.env"
)

monitor_pid=
stage_pid=
stop_monitor() {
    local pid=$monitor_pid
    monitor_pid=
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid"
}

cleanup() {
    local status=$?
    if [[ -n $stage_pid ]]; then
        kill -TERM -- "-$stage_pid" 2>/dev/null || kill -TERM "$stage_pid" 2>/dev/null || true
        if kill -0 -- "-$stage_pid" 2>/dev/null; then
            sleep 1
            kill -KILL -- "-$stage_pid" 2>/dev/null || true
        fi
        wait "$stage_pid" 2>/dev/null || true
    fi
    if [[ -n $monitor_pid ]]; then
        stop_monitor || true
    fi
    if ((status != 0)); then
        printf 'Benchmark stopped with status %s. Results and logs are in %s\n' "$status" "$output_dir" >&2
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

run_stage() {
    local name=$1 result_file=$2 duration=$3 status=0
    shift 3
    printf 'Running %s\n' "$name"
    setsid timeout --kill-after=5s "$duration" "$PYTHON_BIN" -u "$@" > "$output_dir/$name.log" 2>&1 &
    stage_pid=$!
    wait "$stage_pid" || status=$?
    stage_pid=
    if ((status != 0)); then
        tail -n 20 -- "$output_dir/$name.log" >&2 || true
        return "$status"
    fi
    if [[ -n $result_file && ! -s $output_dir/$result_file ]]; then
        fail "$name did not write $result_file. See $output_dir/$name.log."
    fi
}

gpu_csv="$output_dir/gpu_util.csv"
"$PYTHON_BIN" -u scripts/gpu_monitor.py sample "$gpu_csv" > "$output_dir/gpu_monitor.log" 2>&1 &
monitor_pid=$!
ready_deadline=$((SECONDS + 5))
until [[ -s $gpu_csv ]]; do
    if ! kill -0 "$monitor_pid" 2>/dev/null || ((SECONDS >= ready_deadline)); then
        cat -- "$output_dir/gpu_monitor.log" >&2
        fail 'GPU monitor did not produce an initial sample.'
    fi
    sleep 0.1
done

quality_json="$output_dir/quality.json"
run_json="$output_dir/run.json"
scenario_timing="$output_dir/scenario_timing.json"
if [[ $run_quality == 1 ]]; then
    run_stage quality quality.json 45m "$QUALITY_SCRIPT" --url "$BASE_URL" --out "$quality_json"
fi
if ((quality_only)); then
    stop_monitor || fail "GPU sampling failed. See $output_dir/gpu_monitor.log."
    printf 'Quality-only diagnostic saved to %s\n' "$output_dir"
    exit 0
fi
run_stage loadgen run.json 35m scripts/gpu_monitor.py record-windows "$scenario_timing" -- \
    "$PYTHON_BIN" -u "$LOADGEN_SCRIPT" --url "$BASE_URL" --scenarios "$SCENARIOS" --out "$run_json"

stop_monitor || fail "GPU sampling failed. See $output_dir/gpu_monitor.log."
"$PYTHON_BIN" scripts/gpu_monitor.py summarize "$gpu_csv" "$run_json" \
    --scenario-timing "$scenario_timing" | tee "$output_dir/gpu_summary.txt"
if [[ $SCENARIOS == S3,S1,S2,S4 ]]; then
    run_stage score '' 30s "$SCORE_SCRIPT" --baseline "$BASELINE_JSON" --quality "$quality_json" --run "$run_json"
    cat -- "$output_dir/score.log"
else
    printf '%s diagnostic. An overall contest score requires all four scenarios.\n' "$SCENARIOS" | tee "$output_dir/score.log"
fi
printf 'Results saved to %s\n' "$output_dir"
