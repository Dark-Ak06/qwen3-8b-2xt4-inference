#!/usr/bin/env bash
set -euo pipefail

SECONDS=0
deadline=$((14 * 60))
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

fail() {
    printf 'Startup failed after %ss: %s\n' "$SECONDS" "$*" >&2
    exit 1
}

if [[ -n ${STARTUP_BUDGET_SECONDS:-} ]]; then
    [[ $STARTUP_BUDGET_SECONDS =~ ^[1-9][0-9]{0,2}$ ]] && ((STARTUP_BUDGET_SECONDS <= deadline)) \
        || fail 'Startup budget must be between 1 and 840 seconds.'
    deadline=$STARTUP_BUDGET_SECONDS
fi

set -a
source configs/default.env
if [[ -n ${CONFIG_FILE:-} ]]; then
    [[ -f $CONFIG_FILE ]] || fail "Config file not found: $CONFIG_FILE"
    [[ $CONFIG_FILE == /* ]] || CONFIG_FILE=./$CONFIG_FILE
    source "$CONFIG_FILE"
fi
set +a
python=${PYTHON_BIN:-python3}

case "$QUANT" in
    awq|gptq|compressed-tensors) quant_args=(--quantization "$QUANT") ;;
    none) quant_args=() ;;
    *) fail 'QUANT must be awq, gptq, compressed-tensors, or none.' ;;
esac
case "${ENABLE_PREFIX_CACHING,,}" in
    1|true|yes|on) prefix_flag=--enable-prefix-caching ;;
    0|false|no|off) prefix_flag=--disable-prefix-caching ;;
    *) fail 'ENABLE_PREFIX_CACHING must be true or false.' ;;
esac
[[ $REPLICA_COUNT == 1 || $REPLICA_COUNT == 2 ]] || fail 'REPLICA_COUNT must be 1 or 2.'
[[ $TENSOR_PARALLEL_SIZE == 1 || ( $TENSOR_PARALLEL_SIZE == 2 && $REPLICA_COUNT == 1 ) ]] \
    || fail 'TENSOR_PARALLEL_SIZE must be 1, or 2 with one replica.'
[[ $START_FOREGROUND == 0 || $START_FOREGROUND == 1 ]] || fail 'START_FOREGROUND must be 0 or 1.'
read -r -a gpu_devices <<< "${GPU_DEVICES//,/ }"
((${#gpu_devices[@]} >= REPLICA_COUNT * TENSOR_PARALLEL_SIZE)) || fail 'GPU_DEVICES must list a device for each worker.'
if ((REPLICA_COUNT == 2 || TENSOR_PARALLEL_SIZE == 2)); then
    [[ ${gpu_devices[0]} != "${gpu_devices[1]}" ]] || fail 'Workers must use distinct GPU devices.'
fi

read -r -a ports <<< "${PORTS//,/ }"
[[ ${#ports[@]} -eq 3 ]] || fail 'PORTS must list the router, replica 0, and replica 1 ports.'
for port in "${ports[@]}"; do
    [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port <= 65535)) || fail "Invalid port: $port"
done
[[ ${ports[0]} != "${ports[1]}" && ${ports[0]} != "${ports[2]}" && ${ports[1]} != "${ports[2]}" ]] || fail 'PORTS must be distinct.'
if ((REPLICA_COUNT == 1)); then
    [[ -z $EAGLE3_REPLICAS ]] || fail 'The single-replica launch requires EAGLE3_REPLICAS to be empty.'
    service_ports=("${ports[0]}")
else
    service_ports=("${ports[1]}" "${ports[2]}" "${ports[0]}")
fi

read -r -a eagle_replicas <<< "${EAGLE3_REPLICAS//,/ }"
eagle_enabled=(0 0)
speculative_args=()
engine_overrides=()
[[ $ENFORCE_EAGER == 0 || $ENFORCE_EAGER == 1 ]] || fail 'ENFORCE_EAGER must be 0 or 1.'
[[ $DISABLE_CUDAGRAPHS == 0 || $DISABLE_CUDAGRAPHS == 1 ]] || fail 'DISABLE_CUDAGRAPHS must be 0 or 1.'
if ((ENFORCE_EAGER)); then
    engine_overrides+=(--enforce-eager)
fi
if ((DISABLE_CUDAGRAPHS)); then
    engine_overrides+=(--compilation-config '{"cudagraph_mode":"NONE"}')
fi
if [[ -n $LONG_PREFILL_TOKEN_THRESHOLD ]]; then
    [[ $LONG_PREFILL_TOKEN_THRESHOLD =~ ^[1-9][0-9]*$ ]] || fail 'LONG_PREFILL_TOKEN_THRESHOLD must be a positive integer.'
    engine_overrides+=(--long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD")
fi
if [[ -n $MAX_NUM_ACTIVE_SEQS ]]; then
    [[ $MAX_NUM_ACTIVE_SEQS =~ ^[1-9][0-9]*$ ]] || fail 'MAX_NUM_ACTIVE_SEQS must be a positive integer.'
    engine_overrides+=(--max-num-active-seqs "$MAX_NUM_ACTIVE_SEQS")
fi
if [[ -n $NGRAM_TOKENS ]]; then
    [[ $NGRAM_TOKENS =~ ^[1-9][0-9]*$ ]] || fail 'NGRAM_TOKENS must be a positive integer.'
    [[ $NGRAM_LOOKUP_MIN =~ ^[1-9][0-9]*$ && $NGRAM_LOOKUP_MAX =~ ^[1-9][0-9]*$ ]] \
        || fail 'N-gram lookup bounds must be positive integers.'
    ((NGRAM_LOOKUP_MIN <= NGRAM_LOOKUP_MAX)) || fail 'N-gram lookup minimum cannot exceed the maximum.'
    ((${#eagle_replicas[@]} == 0)) || fail 'N-gram and EAGLE3 cannot be enabled together.'
    engine_overrides+=(--speculative-config "{\"method\":\"ngram\",\"num_speculative_tokens\":$NGRAM_TOKENS,\"prompt_lookup_min\":$NGRAM_LOOKUP_MIN,\"prompt_lookup_max\":$NGRAM_LOOKUP_MAX}")
fi
if ((${#eagle_replicas[@]})); then
    [[ -d $EAGLE3_PATH ]] || fail 'Set EAGLE3_PATH to the local draft checkpoint directory.'
    [[ $EAGLE3_TOKENS =~ ^[1-9][0-9]*$ ]] || fail 'EAGLE3_TOKENS must be a positive integer.'
    for id in "${eagle_replicas[@]}"; do
        [[ $id == 0 || $id == 1 ]] || fail "Invalid EAGLE3 replica ID: $id"
        eagle_enabled[id]=1
    done
    spec_json=$("$python" -c 'import json, sys; print(json.dumps({"method": "eagle3", "model": sys.argv[1], "num_speculative_tokens": int(sys.argv[2])}))' \
        "$EAGLE3_PATH" "$EAGLE3_TOKENS") || fail 'Could not build the EAGLE3 configuration.'
    speculative_args=(--speculative-config "$spec_json")
fi

mkdir -p logs "$START_LOG_DIR"
# Keep the lock in the server processes so a second launch cannot overwrite live logs.
exec 9>logs/.start.lock
flock -n 9 || fail 'This checkout already has a startup or server process running.'
"$python" - "${service_ports[@]}" <<'PY' || fail 'The configured loopback ports must be available.'
import socket
import sys

for port in map(int, sys.argv[1:]):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            sys.exit(f"Port {port}: {exc}")
PY

pids=()
replica_logs=()
stage_pid=
prefetch_pid=
cleanup_services=1
finish() {
    local status=$? pid log
    if ((status != 0 && ${#pids[@]})); then
        {
            df -h /dev/shm || true
            if [[ -r /sys/fs/cgroup/memory.events ]]; then
                cat /sys/fs/cgroup/memory.events
            fi
            for log in "${replica_logs[@]}"; do
                printf '\nLast lines of %s\n' "$log"
                tail -n 25 "$log" || true
            done
        } >"$START_LOG_DIR/startup_failure.log" 2>&1
    fi
    if ((cleanup_services)); then
        local groups=(${stage_pid:+"$stage_pid"} ${prefetch_pid:+"$prefetch_pid"} "${pids[@]}")
        for pid in "${groups[@]}"; do
            kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
        done
        for pid in "${groups[@]}"; do
            kill -0 -- "-$pid" 2>/dev/null && sleep 1
            kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        done
    fi
    for log in "${replica_logs[@]}"; do
        printf '\n%s\n' "$log"
        grep -Ei '(GPU KV cache size|Available KV cache memory|Maximum concurrency)' "$log" || printf 'GPU KV cache size line unavailable\n'
        grep -Ei 'Using .*(attention|triton|flashinfer|flashmla|xformers|torch_sdpa).*backend|Selected .*attention backend|Using AttentionBackendEnum' "$log" \
            || printf 'Attention backend line unavailable\n'
    done
    return "$status"
}
trap finish EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

run_startup_stage() {
    local name=$1 stdout_log=$2 stderr_log=$3 status=0 remaining=$((deadline - SECONDS))
    shift 3
    ((remaining > 0)) || fail "The 14-minute startup deadline expired before $name."
    printf 'Startup stage %s started at %ss\n' "$name" "$SECONDS"
    if [[ $stdout_log == "$stderr_log" ]]; then
        setsid timeout --kill-after=1s "${remaining}s" "$@" </dev/null 9>&- >"$stdout_log" 2>&1 &
    else
        setsid timeout --kill-after=1s "${remaining}s" "$@" </dev/null 9>&- >"$stdout_log" 2>"$stderr_log" &
    fi
    stage_pid=$!
    wait "$stage_pid" || status=$?
    case "$status" in
        0) stage_pid=; printf 'Startup stage %s completed at %ss\n' "$name" "$SECONDS" ;;
        124|137) fail "The 14-minute startup deadline expired during $name." ;;
        *) fail "$name exited with status $status. See $START_LOG_DIR." ;;
    esac
}

dependency_args=("$VLLM_VERSION")
if [[ ${INSTALL_BENCHMARK_DEPS:-0} == 1 ]]; then
    dependency_args+=(--benchmark)
fi
if [[ -n $WHEELS_DIR && -d $WHEELS_DIR ]]; then
    dependency_args+=(--wheels-dir "$WHEELS_DIR")
fi

checkpoint_args=("$QUANT")
if [[ -n $MODEL_DIR ]]; then
    checkpoint_args+=("$MODEL_DIR")
fi
if [[ -n ${W8A8_MODE:-} ]]; then
    checkpoint_args+=(--w8a8-mode "$W8A8_MODE")
fi
if [[ ${FP16_TP2_BASELINE_ARGS:-0} == 1 ]]; then
    [[ $QUANT == none && $TENSOR_PARALLEL_SIZE == 2 && ${#engine_overrides[@]} == 2 && -n $NGRAM_TOKENS ]] \
        || fail 'The FP16 TP2 experiment requires the pinned checkpoint and n-gram settings.'
    if [[ -n ${FP16_TP2_BATCHED_TOKENS:-} ]]; then
        [[ $FP16_TP2_BATCHED_TOKENS =~ ^[1-9][0-9]*$ ]] || fail 'Invalid FP16 TP2 batch budget.'
        engine_overrides+=(--max-num-batched-tokens "$FP16_TP2_BATCHED_TOKENS")
    fi
    if [[ -n ${FP16_TP2_ATTENTION_BACKEND:-} ]]; then
        [[ $FP16_TP2_ATTENTION_BACKEND == FLEX_ATTENTION ]] || fail 'Invalid experimental FP16 TP2 attention backend.'
        engine_overrides+=(--attention-backend "$FP16_TP2_ATTENTION_BACKEND")
    fi
    checkpoint_args+=(--pinned-fp16)

    # Bound only the startup compiler pool. Keep the warmup workload and
    # graph capture intact, including on a warm AOT cache.
    warmup_threads=$(( $(nproc) / TENSOR_PARALLEL_SIZE ))
    ((warmup_threads >= 1)) || warmup_threads=1
    ((warmup_threads <= 4)) || warmup_threads=4
    export VLLM_TRITON_JIT_WARMUP_NUM_THREADS=$warmup_threads
    printf 'Triton startup compiler threads per rank: %s\n' "$warmup_threads"

    if [[ -n ${CHECKPOINT_PYTHON_BIN:-} && -z $MODEL_DIR ]]; then
        remaining=$((deadline - SECONDS))
        ((remaining > 0)) || fail "The 14-minute startup deadline expired before checkpoint preparation."
        printf 'Startup stage FP16 checkpoint prefetch started at %ss\n' "$SECONDS"
        setsid timeout --kill-after=1s "${remaining}s" "$CHECKPOINT_PYTHON_BIN" scripts/checkpoint.py \
            "${checkpoint_args[@]}" </dev/null 9>&- >"$START_LOG_DIR/checkpoint_path.txt" \
            2>"$START_LOG_DIR/checkpoint_prefetch.log" &
        prefetch_pid=$!
    fi
fi
if [[ ${FP16_TP2_BASELINE_ARGS:-0} == 1 && ${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-0} == 1 ]]; then
    run_startup_stage 'CUDA driver link setup' "$START_LOG_DIR/cuda_link_dir.txt" "$START_LOG_DIR/cuda_driver.log" \
        env CUDA_VISIBLE_DEVICES="${gpu_devices[0]},${gpu_devices[1]}" \
        "$python" scripts/cuda_driver.py "${VLLM_CACHE_ROOT:-$START_LOG_DIR}"
    IFS= read -r cuda_link_dir <"$START_LOG_DIR/cuda_link_dir.txt" || fail 'CUDA driver link directory unavailable.'
    export FLASHINFER_EXTRA_LDFLAGS="-L$cuda_link_dir${FLASHINFER_EXTRA_LDFLAGS:+ $FLASHINFER_EXTRA_LDFLAGS}"
fi
run_startup_stage 'package setup' "$START_LOG_DIR/install.log" "$START_LOG_DIR/install.log" \
    "$python" scripts/startup_dependencies.py "${dependency_args[@]}"
checkpoint_ready=0
if [[ -n $prefetch_pid ]]; then
    if wait "$prefetch_pid"; then
        checkpoint_ready=1
        printf 'Startup stage FP16 checkpoint prefetch ready by %ss\n' "$SECONDS"
    else
        printf 'FP16 checkpoint prefetch failed. Retrying with the serving environment.\n' >&2
    fi
    prefetch_pid=
fi
if (( ! checkpoint_ready )); then
    run_startup_stage 'checkpoint preparation' "$START_LOG_DIR/checkpoint_path.txt" "$START_LOG_DIR/checkpoint.log" \
        "$python" scripts/checkpoint.py "${checkpoint_args[@]}"
fi
IFS= read -r MODEL_DIR < "$START_LOG_DIR/checkpoint_path.txt" || fail 'Checkpoint path unavailable.'
export MODEL_DIR
printf 'Startup stage model initialization started at %ss\n' "$SECONDS"

for ((id = 0; id < REPLICA_COUNT; id++)); do
    log="$START_LOG_DIR/replica_$id.log"
    replica_logs+=("$log")
    args=(--port "${service_ports[id]}" --served-model-name qwen3-8b
        --dtype half --tensor-parallel-size "$TENSOR_PARALLEL_SIZE")
    if [[ ${FP16_TP2_BASELINE_ARGS:-0} != 1 ]]; then
        args+=(--host 127.0.0.1 --max-num-seqs "$MAX_NUM_SEQS"
            --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" --max-model-len "$MAX_MODEL_LEN"
            --gpu-memory-utilization "$GPU_MEM_UTIL" --cpu-offload-gb "$CPU_OFFLOAD_GB"
            --attention-backend "$ATTENTION_BACKEND" --enable-chunked-prefill
            "$prefix_flag" "${quant_args[@]}")
        if [[ -n ${ROUTER_EVENT_LOG:-} ]]; then
            args+=(--enable-request-id-headers)
        fi
    fi
    args+=("${engine_overrides[@]}")
    if ((eagle_enabled[id])); then
        args+=("${speculative_args[@]}")
    fi
    devices=${gpu_devices[id]}
    if ((TENSOR_PARALLEL_SIZE == 2)); then
        devices=${gpu_devices[0]},${gpu_devices[1]}
    fi
    CUDA_VISIBLE_DEVICES=$devices setsid "$python" -u -m vllm.entrypoints.cli.main serve "$MODEL_DIR" \
        "${args[@]}" </dev/null >"$log" 2>&1 &
    pids+=("$!")
done

service_logs=("${replica_logs[@]}")
if ((REPLICA_COUNT == 2)); then
    BACKENDS="${BACKENDS:-http://127.0.0.1:${ports[1]},http://127.0.0.1:${ports[2]}}" \
        CUDA_VISIBLE_DEVICES= setsid "$python" -u server/router.py --port "${ports[0]}" \
        </dev/null >"$START_LOG_DIR/router.log" 2>&1 &
    pids+=("$!")
    service_logs+=("$START_LOG_DIR/router.log")
fi

healthy() {
    local code
    ((SECONDS < deadline)) || return 1
    code=$(curl --noproxy '*' --silent --output /dev/null --write-out '%{http_code}' \
        --max-time 1 "http://127.0.0.1:$1/health") && [[ $code == 2?? ]]
}

while ((SECONDS < deadline)); do
    for i in "${!pids[@]}"; do
        if ! kill -0 "${pids[i]}" 2>/dev/null; then
            tail -n 20 "${service_logs[i]}" >&2 || true
            fail "Service exited during startup. See ${service_logs[i]}."
        fi
    done
    ready=1
    for port in "${service_ports[@]}"; do
        if ! healthy "$port"; then
            ready=0
            break
        fi
    done
    if ((ready && SECONDS < deadline)); then
        printf 'Stack ready in %ss at http://127.0.0.1:%s (service PIDs: %s)\n' \
            "$SECONDS" "${ports[0]}" "${pids[*]}"
        if ((START_FOREGROUND)); then
            while true; do
                for i in "${!pids[@]}"; do
                    if ! kill -0 "${pids[i]}" 2>/dev/null; then
                        status=0
                        wait "${pids[i]}" || status=$?
                        fail "Service exited with status $status. See ${service_logs[i]}."
                    fi
                done
                sleep 1
            done
        fi
        cleanup_services=0
        exit 0
    fi
    ((SECONDS < deadline)) || break
    sleep 1
done
fail "The 14-minute deadline expired waiting for /health. See $START_LOG_DIR."
