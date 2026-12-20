#!/bin/bash
# lab2:在 pdd-0 内起单个 vLLM(GPU0,端口 8000),等待就绪,并抽取启动日志里的容量信息。
#
# 用法: bash lab2-up.sh
# 可选环境变量:
#   MAXSEQS  --max-num-seqs,默认 1024(让瓶颈由 KV 容量和算力决定,而不是被它卡住)
#   MBT      --max-num-batched-tokens,默认不设(用 vLLM 默认值,启动日志里会打印实际值)
#   MODEL    模型名,默认 Qwen/Qwen3-32B
#   MAXLEN   --max-model-len,默认 40960
#   PORT     监听端口,默认 8000
# 停止: bash pdd-down.sh
set -eu

MODEL=${MODEL:-Qwen/Qwen3-32B}
MAXLEN=${MAXLEN:-40960}
MAXSEQS=${MAXSEQS:-1024}
PORT=${PORT:-8000}
LOGDIR=/root/lab2            # vLLM 日志与启动信息放这里
mkdir -p "$LOGDIR"

# ---- 前置检查:避免叠着启动、或 GPU 显存还没释放 ----
if pgrep -f "vllm serve" >/dev/null; then
  echo "FATAL: 已有 vllm 实例,先执行 pdd-down.sh"; exit 1
fi
# 8 张卡的已用显存之和;停实例后需要几十秒才释放
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
if [ "$USED" -ge 1000 ]; then
  echo "FATAL: GPU 显存未释放(${USED} MiB),先执行 pdd-down.sh"; exit 1
fi

# MBT 没设置就不传这个参数
MBTARG=""
[ -n "${MBT:-}" ] && MBTARG="--max-num-batched-tokens $MBT"

echo "[$(date +%T)] starting vLLM: model=$MODEL max-model-len=$MAXLEN max-num-seqs=$MAXSEQS mbt=${MBT:-default} port=$PORT"
# 引擎参数:TP1 单卡;关闭 prefix caching(随机 prompt 本来也不会命中,且避免干扰);
# gpu-memory-utilization 0.92 与此前实验一致。CUDA_VISIBLE_DEVICES=0 只用 GPU0。
CUDA_VISIBLE_DEVICES=0 nohup vllm serve "$MODEL" \
  --tensor-parallel-size 1 --max-model-len "$MAXLEN" \
  --gpu-memory-utilization 0.92 --no-enable-prefix-caching --max-num-seqs "$MAXSEQS" $MBTARG \
  --host 0.0.0.0 --port "$PORT" \
  > "$LOGDIR/vllm.log" 2>&1 &
PID=$!
echo "pid=$PID  log=$LOGDIR/vllm.log"

# ---- 等待就绪(加载权重 + 捕获 cudagraph,约 1~2 分钟)----
until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
  # 进程已退出(例如显存不够、参数错误)就不要一直等,直接打印日志末尾
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "FATAL: vLLM 进程已退出,日志末尾:"; tail -30 "$LOGDIR/vllm.log"; exit 1
  fi
  sleep 5
done
echo "[$(date +%T)] ready"

# ---- 抽取容量相关信息,存档并打印 ----
# GPU KV cache size:KV 总容量(token 数),用来判断各场景放得下多少并发
# Chunked prefill ... max_num_batched_tokens:每步最多处理的 token 数
# cut -c1-400:日志行很长,截断避免刷屏
{
  echo "# startup info ($(date -Is)) MAXSEQS=$MAXSEQS MBT=${MBT:-default}"
  grep -E "GPU KV cache size|Chunked prefill is enabled|caps this instance" "$LOGDIR/vllm.log" | cut -c1-400 | head -10
} | tee "$LOGDIR/startup_info.txt"
echo "LAB2_READY"
