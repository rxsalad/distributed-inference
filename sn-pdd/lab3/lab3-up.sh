#!/bin/bash
# lab3:在 pdd-0 内起 1P1D(P=GPU0:8100,D=GPU1:8200),等待两者就绪,抽取启动信息。
#
# 用法: bash lab3-up.sh                 # 默认 block size
#       BS=128 bash lab3-up.sh          # P2:指定 --block-size(P、D 同值)
# 可选环境变量:
#   BS       --block-size,不设则用 vLLM 默认值(启动信息里会记录实际值)
#   MODEL    默认 Qwen/Qwen3-32B
#   MAXLEN   --max-model-len,默认 40960
#   MAXSEQS  --max-num-seqs,默认 1024
#   P_PORT / D_PORT   默认 8100 / 8200
#   P_GPU / D_GPU     默认 0 / 1
# 停止: bash pdd-down.sh(连 router 一起停)
set -eu

MODEL=${MODEL:-Qwen/Qwen3-32B}
MAXLEN=${MAXLEN:-40960}
MAXSEQS=${MAXSEQS:-1024}
P_PORT=${P_PORT:-8100}; D_PORT=${D_PORT:-8200}
P_GPU=${P_GPU:-0};      D_GPU=${D_GPU:-1}
LOGDIR=/root/lab3
mkdir -p "$LOGDIR"

if pgrep -f "vllm serve" >/dev/null; then
  echo "FATAL: 已有 vllm 实例,先执行 pdd-down.sh"; exit 1
fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
if [ "$USED" -ge 1000 ]; then
  echo "FATAL: GPU 显存未释放(${USED} MiB),先执行 pdd-down.sh"; exit 1
fi

BSARG=""
[ -n "${BS:-}" ] && BSARG="--block-size $BS"

# 传输走单节点 cuda_ipc;UCX_PROTO_INFO=y 让日志打印协议选择,用来确认没有退回 tcp(自测第 4 项)
export UCX_TLS=cuda_ipc,cuda_copy,sm,tcp
export UCX_PROTO_INFO=y
export VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1

# $1=角色(p|d) $2=GPU $3=端口 $4=side channel 端口 $5=kv_role
start() {
  local name=$1 gpu=$2 port=$3 side=$4 role=$5
  local cfg="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\"}"
  CUDA_VISIBLE_DEVICES=$gpu VLLM_NIXL_SIDE_CHANNEL_PORT=$side nohup vllm serve "$MODEL" \
    --tensor-parallel-size 1 --max-model-len "$MAXLEN" \
    --gpu-memory-utilization 0.92 --no-enable-prefix-caching --max-num-seqs "$MAXSEQS" $BSARG \
    --kv-transfer-config "$cfg" \
    --host 0.0.0.0 --port "$port" \
    > "$LOGDIR/vllm-$name.log" 2>&1 &
  echo $!
}

echo "[$(date +%T)] starting 1P1D: model=$MODEL block-size=${BS:-default} P=GPU$P_GPU:$P_PORT D=GPU$D_GPU:$D_PORT"
PPID_=$(start p "$P_GPU" "$P_PORT" 5600 kv_producer)
DPID_=$(start d "$D_GPU" "$D_PORT" 5700 kv_consumer)
echo "P pid=$PPID_ log=$LOGDIR/vllm-p.log;  D pid=$DPID_ log=$LOGDIR/vllm-d.log"

for who in "p $P_PORT $PPID_" "d $D_PORT $DPID_"; do
  set -- $who
  until curl -sf "http://127.0.0.1:$2/health" >/dev/null; do
    if ! kill -0 "$3" 2>/dev/null; then
      echo "FATAL: $1 实例进程已退出,日志末尾:"; tail -30 "$LOGDIR/vllm-$1.log"; exit 1
    fi
    sleep 5
  done
  echo "[$(date +%T)] $1 ready"
done

{
  echo "# startup info ($(date -Is)) BS=${BS:-default} MAXSEQS=$MAXSEQS"
  for n in p d; do
    echo "## $n"
    # KV 容量、实际 block size、NIXL 与 UCX 相关行
    grep -E "GPU KV cache size|block_size|block size|NixlConnector|kv_load_failure|Chunked prefill is enabled" "$LOGDIR/vllm-$n.log" | cut -c1-300 | head -12
  done
} | tee "$LOGDIR/startup_info_bs${BS:-default}.txt"
echo "LAB3_UP_READY"
