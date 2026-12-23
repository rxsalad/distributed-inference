#!/bin/bash
# lab4:在 pdd-0 内按布局起 vLLM 实例,等待全部就绪,写实例清单 /root/lab4/instances.tsv。
#
# 聚合:   MODE=agg GPUS="0 1 2 3 4" bash lab4-up.sh        # 每张卡一个聚合实例,端口 8000+GPU
# PDD:    MODE=pd P_GPUS="0 1 2" D_GPUS="3 4" bash lab4-up.sh   # P 端口 8100+GPU,D 端口 8200+GPU
# 可选环境变量:
#   MODEL(默认 Qwen/Qwen3-32B)、MAXLEN(40960)、MAXSEQS(1024)
#   MNBT   --max-num-batched-tokens;不设则用 vLLM 缺省值(lab4 的聚合只用缺省)
#   BS     --block-size;不设则用缺省值(64)
# 每个实例的 NIXL side channel 端口 = 5600 + GPU 号(各实例互不相同)。
# 停止: bash pdd-down.sh(连 router 一起停)
set -eu

MODE=${MODE:?需要 MODE=agg 或 pd}
MODEL=${MODEL:-Qwen/Qwen3-32B}
MAXLEN=${MAXLEN:-40960}
MAXSEQS=${MAXSEQS:-1024}
LOGDIR=/root/lab4
mkdir -p "$LOGDIR"

case "$MODE" in
  agg) GPU_LIST="${GPUS:?agg 模式需要 GPUS}" ;;
  pd)  GPU_LIST="${P_GPUS:?pd 模式需要 P_GPUS} ${D_GPUS:?pd 模式需要 D_GPUS}" ;;
  *) echo "FATAL: MODE 只能是 agg 或 pd"; exit 1 ;;
esac

if pgrep -f "vllm serve" >/dev/null; then
  echo "FATAL: 已有 vllm 实例,先执行 pdd-down.sh"; exit 1
fi
for g in $GPU_LIST; do
  USED=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "$USED" -ge 1000 ]; then echo "FATAL: GPU$g 显存未释放(${USED} MiB),先执行 pdd-down.sh"; exit 1; fi
done

EXTRA=""
[ -n "${MNBT:-}" ] && EXTRA="$EXTRA --max-num-batched-tokens $MNBT"
[ -n "${BS:-}" ]   && EXTRA="$EXTRA --block-size $BS"

export UCX_TLS=cuda_ipc,cuda_copy,sm,tcp
export UCX_PROTO_INFO=y
export VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1

# $1=名字 $2=GPU $3=端口 $4=kv_role(空=聚合)
start() {
  local name=$1 gpu=$2 port=$3 role=$4
  local kv=""
  if [ -n "$role" ]; then
    kv="--kv-transfer-config {\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\"}"
  fi
  CUDA_VISIBLE_DEVICES=$gpu VLLM_NIXL_SIDE_CHANNEL_PORT=$((5600 + gpu)) nohup vllm serve "$MODEL" \
    --tensor-parallel-size 1 --max-model-len "$MAXLEN" \
    --gpu-memory-utilization 0.92 --no-enable-prefix-caching --max-num-seqs "$MAXSEQS" $EXTRA \
    $kv --host 0.0.0.0 --port "$port" \
    > "$LOGDIR/vllm-$name.log" 2>&1 &
  echo $!
}

: > "$LOGDIR/instances.tsv.tmp"
declare -A PIDS
echo "[$(date +%T)] starting MODE=$MODE model=$MODEL mnbt=${MNBT:-default} bs=${BS:-default}"
if [ "$MODE" = agg ]; then
  for g in $GPUS; do
    n="a$g"; port=$((8000 + g)); PIDS[$n]=$(start "$n" "$g" "$port" "")
    printf "%s\tagg\t%s\t%s\n" "$n" "$g" "$port" >> "$LOGDIR/instances.tsv.tmp"
  done
else
  for g in $P_GPUS; do
    n="p$g"; port=$((8100 + g)); PIDS[$n]=$(start "$n" "$g" "$port" kv_producer)
    printf "%s\tp\t%s\t%s\n" "$n" "$g" "$port" >> "$LOGDIR/instances.tsv.tmp"
  done
  for g in $D_GPUS; do
    n="d$g"; port=$((8200 + g)); PIDS[$n]=$(start "$n" "$g" "$port" kv_consumer)
    printf "%s\td\t%s\t%s\n" "$n" "$g" "$port" >> "$LOGDIR/instances.tsv.tmp"
  done
fi

# 逐个等就绪;任何一个进程提前退出就报错
while IFS=$'\t' read -r n role g port; do
  until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    if ! kill -0 "${PIDS[$n]}" 2>/dev/null; then
      echo "FATAL: $n 进程已退出,日志末尾:"; tail -30 "$LOGDIR/vllm-$n.log"; exit 1
    fi
    sleep 5
  done
  echo "[$(date +%T)] $n ($role, GPU$g, :$port) ready"
done < "$LOGDIR/instances.tsv.tmp"
mv "$LOGDIR/instances.tsv.tmp" "$LOGDIR/instances.tsv"

{
  echo "# startup info ($(date -Is)) MODE=$MODE MNBT=${MNBT:-default} BS=${BS:-default}"
  while IFS=$'\t' read -r n role g port; do
    echo "## $n"
    grep -E "GPU KV cache size|block_size|NixlConnector|kv_load_failure|Chunked prefill is enabled" "$LOGDIR/vllm-$n.log" | cut -c1-300 | head -8
  done < "$LOGDIR/instances.tsv"
} | tee "$LOGDIR/startup_info_$MODE.txt"
echo "LAB4_UP_READY"
