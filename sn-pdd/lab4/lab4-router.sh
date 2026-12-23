#!/bin/bash
# lab4:按 /root/lab4/instances.tsv 起 1 个 vllm-router(有 p/d 角色则 PD 模式,否则普通模式)。
#
# 用法: bash lab4-router.sh            (先用 lab4-up.sh 起好实例)
# 可选环境变量:PORT(9000)、CPUS(168-223)、PROM(29100)、POLICY(round_robin)
# 停止: bash pdd-down.sh
set -eu

PORT=${PORT:-9000}
CPUS=${CPUS:-168-223}
PROM=${PROM:-29100}
POLICY=${POLICY:-round_robin}
LOGDIR=/root/lab4
INST=$LOGDIR/instances.tsv
[ -s "$INST" ] || { echo "FATAL: 没有 $INST,先运行 lab4-up.sh"; exit 1; }

if ! python3 -c "import vllm_router" 2>/dev/null; then
  echo "FATAL: 没有安装 vllm-router(pip install vllm-router==0.1.18.1)"; exit 1
fi
if ps -eo stat=,comm=,args= | grep -v '^Z' | grep -E 'vllm::router|vllm_router.launch_router' | grep -v grep >/dev/null; then
  echo "FATAL: router 已在运行,先执行 pdd-down.sh"; exit 1
fi

ARGS=""
if cut -f2 "$INST" | grep -qx p; then
  MODE=pd
  ARGS="--vllm-pd-disaggregation --kv-connector nixl"
  while IFS=$'\t' read -r n role g port; do
    [ "$role" = p ] && ARGS="$ARGS --prefill http://127.0.0.1:$port"
  done < "$INST"
  while IFS=$'\t' read -r n role g port; do
    [ "$role" = d ] && ARGS="$ARGS --decode http://127.0.0.1:$port"
  done < "$INST"
else
  MODE=agg
  URLS=""
  while IFS=$'\t' read -r n role g port; do URLS="$URLS http://127.0.0.1:$port"; done < "$INST"
  ARGS="--worker-urls$URLS"
fi
while IFS=$'\t' read -r n role g port; do
  curl -sf "http://127.0.0.1:$port/health" >/dev/null || { echo "FATAL: $n(:$port)不可达"; exit 1; }
done < "$INST"

echo "[$(date +%T)] starting router MODE=$MODE port=$PORT policy=$POLICY cpus=$CPUS"
echo "args: $ARGS"
# --disable-retries:失败时不静默重试,避免掩盖问题
nohup taskset -c "$CPUS" python3 -m vllm_router.launch_router \
  --host 127.0.0.1 --port "$PORT" $ARGS \
  --policy "$POLICY" --disable-retries \
  --prometheus-port "$PROM" \
  > "$LOGDIR/router.log" 2>&1 &
PID=$!
echo "pid=$PID  log=$LOGDIR/router.log"
for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "[$(date +%T)] router ready"; echo "LAB4_ROUTER_READY"; exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "FATAL: router 进程已退出,日志末尾:"; tail -20 "$LOGDIR/router.log"; exit 1
  fi
  sleep 2
done
echo "FATAL: 60 s 内 router 未就绪,日志末尾:"; tail -20 "$LOGDIR/router.log"; exit 1
