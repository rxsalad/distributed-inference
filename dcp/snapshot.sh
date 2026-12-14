#!/usr/bin/env bash
# 采集 vLLM 进程信息快照（只读）。
#
# 用法（在 nuc 上，且 kubectl 指向实验集群）：
#   ./snapshot.sh <tp8|dcp|dpa> [pod] [pod 内的 vllm 启动日志路径]
#
# 示例：
#   ./snapshot.sh tp8
#   ./snapshot.sh dpa server-0 /root/vllm.log
#
# 在 Pod 里只执行只读命令（ps / nvidia-smi / ss / grep），不在 Pod 内写任何文件；
# 结果全部写到本地 results/<scheme>/process-<时间戳>/ 下。
set -uo pipefail

SCHEME="${1:-}"
POD="${2:-server-0}"
LOG="${3:-}"

case "$SCHEME" in
  tp8|dcp|dpa) ;;
  *) echo "用法: $0 <tp8|dcp|dpa> [pod] [pod内启动日志路径]" >&2; exit 2 ;;
esac

if ! kubectl get pod "$POD" >/dev/null 2>&1; then
  echo "找不到 Pod: ${POD}（检查 kubectl context）" >&2
  exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/results/$SCHEME/process-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

# 通过 stdin 把脚本交给 Pod 里的 bash，避免匹配关键字出现在进程命令行里被 ps 误捕。
rexec() { kubectl exec -i "$POD" -- env "LOG=$LOG" bash -s; }

echo "[1/6] 元信息"
{
  echo "scheme: $SCHEME"
  echo "pod:    $POD"
  echo "time:   $(date -u +%FT%TZ) (UTC)"
  echo "log:    ${LOG:-<未提供>}"
  echo "--- kubectl get pod"
  kubectl get pod "$POD" -o wide
} > "$OUT/meta.txt" 2>&1
rexec >> "$OUT/meta.txt" 2>&1 <<'EOF'
echo "--- vllm version"
python3 -I -c "import vllm; print(vllm.__version__)" 2>&1
echo "--- nvidia-smi -L"
nvidia-smi -L 2>&1
EOF

echo "[2/6] 进程树 → ps.txt"
rexec > "$OUT/ps.txt" 2>&1 <<'EOF'
if command -v ps >/dev/null 2>&1; then
  ps -eww -o pid,ppid,rss,nlwp,etime,args --forest
else
  echo "# ps 不可用，改读 /proc（列：pid ppid rss_kB threads cmdline）"
  for d in /proc/[0-9]*; do
    p=${d#/proc/}
    [ -r "$d/stat" ] || continue
    ppid=$(awk '{print $4}' "$d/stat" 2>/dev/null)
    rss=$(awk '/VmRSS/{print $2}' "$d/status" 2>/dev/null)
    thr=$(awk '/Threads/{print $2}' "$d/status" 2>/dev/null)
    cmd=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null)
    echo "$p $ppid ${rss:-?} ${thr:-?} $cmd"
  done
fi
EOF

echo "[3/6] GPU 与进程显存 → gpu.txt"
rexec > "$OUT/gpu.txt" 2>&1 <<'EOF'
echo "# 注意：容器内 nvidia-smi 报告的 pid 可能是宿主机 pid，与 ps 的 pid 不一定一致；"
echo "# 对不上时用显存大小和 gpu_uuid 对应到 Worker。"
echo "--- compute apps"
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory --format=csv
echo "--- gpus"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv
EOF

echo "[4/6] 监听端口 → ports.txt"
rexec > "$OUT/ports.txt" 2>&1 <<'EOF'
if command -v ss >/dev/null 2>&1; then
  ss -ltnp
elif command -v netstat >/dev/null 2>&1; then
  netstat -ltnp
else
  echo "ss / netstat 均不可用"
fi
EOF

echo "[5/6] 启动日志关键行 → log_keylines.txt"
if [ -n "$LOG" ]; then
  rexec > "$OUT/log_keylines.txt" 2>&1 <<'EOF'
if [ ! -r "$LOG" ]; then echo "无法读取日志: $LOG"; exit 0; fi
grep -a -E "Initializing a V1 LLM engine|assigned as DP rank|api_server_count|dcp_comm_backend|Using .*(all2all|PrepareAndFinalize|Manager)|Model loading took|Available KV cache memory|GPU KV cache size|Chunked prefill" "$LOG" \
  | grep -a -v "GET /metrics" | cut -c1-300 | sort -u
EOF
else
  echo "未提供日志路径，跳过（可在第 3 个参数传入）" | tee "$OUT/log_keylines.txt"
fi

echo "[6/6] 汇总 → summary.txt"
# 排除自身命令（grep / bash -s）和已退出的僵尸进程（<defunct>，旧服务残留，PID 1 不回收）。
live() { grep -v -E "grep|bash -s|<defunct>" "$OUT/ps.txt"; }
count() { live | grep -c -E "$1" || true; }
ENGINE=$(count "EngineCore")
WORKER=$(count "Worker_")
# DPA 的日志里叫 ApiServer_N，TP8/DCP 叫 APIServer，故忽略大小写匹配。
# DPA 有独立的 VLLM::APIServer_N 进程，按它们计数；TP8/DCP 的 API Server 就是主进程
# `vllm serve`（进程名不含 APIServer），改按"监听 8000 端口的不同 pid 个数"统计。
APISRV=$(live | grep -c -E "VLLM::APIServer" || true)
if [ "$APISRV" -eq 0 ]; then
  APISRV=$(grep -E ":8000[[:space:]]" "$OUT/ports.txt" 2>/dev/null | grep -o "pid=[0-9]*" | sort -u | wc -l | tr -d " ")
fi
COORD=$(count "DPCoordinator")
ZOMBIE=$(grep -c "<defunct>" "$OUT/ps.txt" || true)

case "$SCHEME" in
  tp8|dcp) E_ENGINE=1; E_WORKER=8; E_API=1; E_COORD=0 ;;
  dpa)     E_ENGINE=8; E_WORKER=8; E_API=8; E_COORD=1 ;;
esac

check() { # 名称 实测 预期
  if [ "$2" = "$3" ]; then echo "$1: $2 （与预期一致）"; else echo "$1: $2 （预期 $3，**不一致，需核对**）"; fi
}
{
  echo "方案: $SCHEME    Pod: $POD"
  if [ "$((ENGINE + WORKER + APISRV + COORD))" -eq 0 ]; then
    echo "!! 未发现运行中的 vLLM 进程（EngineCore/Worker/APIServer/DPCoordinator 均为 0）。"
    echo "!! 请确认服务已启动并就绪后再采集；本次快照不具参考价值。"
  fi
  echo "已退出的僵尸进程（<defunct>，已排除）: $ZOMBIE"
  echo "预期值来自旧日志，仅作参考；进程名匹配依赖 ps 里的进程标题，若全为 0 请直接看 ps.txt。"
  check "EngineCore（调度器）进程数" "$ENGINE" "$E_ENGINE"
  check "Worker 进程数" "$WORKER" "$E_WORKER"
  check "APIServer 进程数" "$APISRV" "$E_API"
  check "DPCoordinator 进程数" "$COORD" "$E_COORD"
} | tee "$OUT/summary.txt"

echo
echo "已保存到: $OUT"
