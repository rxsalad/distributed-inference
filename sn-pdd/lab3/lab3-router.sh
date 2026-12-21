#!/bin/bash
# lab3:在 pdd-0 内起 1 个 vllm-router(PD 模式、NIXL),后端是已经起好的 1P1D。
#
# 用法: bash lab3-router.sh            (先用 lab3-up.sh 起好 P、D)
# 可选环境变量:PORT(默认 9000)、P_URL、D_URL、CPUS(默认 168-223)、PROM(默认 29100)
# 停止: bash pdd-down.sh
# 前置: pip install vllm-router==0.1.18.1(Pod 重启后需要重装)
set -eu

PORT=${PORT:-9000}
P_URL=${P_URL:-http://127.0.0.1:8100}
D_URL=${D_URL:-http://127.0.0.1:8200}
CPUS=${CPUS:-168-223}
PROM=${PROM:-29100}
LOGDIR=/root/lab3
mkdir -p "$LOGDIR"

if ! python3 -c "import vllm_router" 2>/dev/null; then
  echo "FATAL: 没有安装 vllm-router(pip install vllm-router==0.1.18.1)"; exit 1
fi
# 已退出但未被回收的僵尸进程(状态 Z)不算在运行,所以按状态过滤
if ps -eo stat=,comm=,args= | grep -v '^Z' | grep -E 'vllm::router|vllm_router.launch_router' | grep -v grep >/dev/null; then
  echo "FATAL: router 已在运行,先执行 pdd-down.sh"; exit 1
fi
for u in "$P_URL" "$D_URL"; do
  curl -sf "$u/health" >/dev/null || { echo "FATAL: $u 不可达,先运行 lab3-up.sh"; exit 1; }
done

echo "[$(date +%T)] starting PD router: port=$PORT P=$P_URL D=$D_URL cpus=$CPUS"
# 一个 P、一个 D,策略不产生分流;--disable-retries 避免失败时静默重试掩盖问题
nohup taskset -c "$CPUS" python3 -m vllm_router.launch_router \
  --host 127.0.0.1 --port "$PORT" \
  --vllm-pd-disaggregation --kv-connector nixl \
  --prefill "$P_URL" --decode "$D_URL" \
  --policy round_robin --disable-retries \
  --prometheus-port "$PROM" \
  > "$LOGDIR/router.log" 2>&1 &
PID=$!
echo "pid=$PID  log=$LOGDIR/router.log"

for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "[$(date +%T)] router ready"; echo "LAB3_ROUTER_READY"; exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "FATAL: router 进程已退出,日志末尾:"; tail -20 "$LOGDIR/router.log"; exit 1
  fi
  sleep 2
done
echo "FATAL: 60 s 内 router 未就绪,日志末尾:"; tail -20 "$LOGDIR/router.log"; exit 1
