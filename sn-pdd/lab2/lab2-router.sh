#!/bin/bash
# lab2:在 pdd-0 内起 1 个 vllm-router(普通转发模式),后端是已经起好的单个 vLLM 实例。
#
# 用法: bash lab2-router.sh            (vLLM 要先用 lab2-up.sh 起好)
# 可选环境变量:
#   PORT     router 监听端口,默认 9000
#   BACKEND  后端地址,默认 http://127.0.0.1:8000
#   CPUS     router 绑核,默认 168-223(与 vLLM 的 CPU 0-111、客户端的 112-167 都不重叠)
#   PROM     router 自己的指标端口,默认 29100
# 停止: bash pdd-down.sh(会连 router 一起停)
#
# 策略用 round_robin:不做分词也不做前缀匹配,测到的是纯转发开销(见 lab2.md §2.1)。
# 前置: pip install vllm-router==0.1.18.1(Pod 重启后需要重装)
set -eu

PORT=${PORT:-9000}
BACKEND=${BACKEND:-http://127.0.0.1:8000}
CPUS=${CPUS:-168-223}
PROM=${PROM:-29100}
LOGDIR=/root/lab2
mkdir -p "$LOGDIR"

if ! python3 -c "import vllm_router" 2>/dev/null; then
  echo "FATAL: 没有安装 vllm-router(pip install vllm-router==0.1.18.1)"; exit 1
fi
if pgrep -x "vllm::router" >/dev/null || pgrep -f vllm_router.launch_router >/dev/null; then
  echo "FATAL: router 已在运行,先执行 pdd-down.sh"; exit 1
fi
if ! curl -sf "$BACKEND/health" >/dev/null; then
  echo "FATAL: 后端 $BACKEND 不可达,先运行 lab2-up.sh"; exit 1
fi

echo "[$(date +%T)] starting router: port=$PORT backend=$BACKEND cpus=$CPUS"
nohup taskset -c "$CPUS" python3 -m vllm_router.launch_router \
  --host 127.0.0.1 --port "$PORT" \
  --policy round_robin --disable-retries \
  --worker-urls "$BACKEND" \
  --prometheus-port "$PROM" \
  > "$LOGDIR/router.log" 2>&1 &
PID=$!
echo "pid=$PID  log=$LOGDIR/router.log"

# 等 router 就绪(最多 60 s);router 的 /health 路径是否存在在自测时确认
for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "[$(date +%T)] router ready"; echo "LAB2_ROUTER_READY"; exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "FATAL: router 进程已退出,日志末尾:"; tail -20 "$LOGDIR/router.log"; exit 1
  fi
  sleep 2
done
echo "FATAL: 60 s 内 router 未就绪,日志末尾:"; tail -20 "$LOGDIR/router.log"; exit 1
